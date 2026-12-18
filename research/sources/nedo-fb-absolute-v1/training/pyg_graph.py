"""Store garment topology in cuGraph-PyG and aggregate with PyG sparse matmul."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from cugraph_pyg.data import GraphStore
from cugraph_pyg.tensor import DistMatrix
from pylibwholegraph.torch import finalize, init
from torch_geometric import EdgeIndex
from torch_geometric.utils import spmm

from nedo.nn.network import MeshGraph


@contextmanager
def graph_storage():
    # cuGraph-PyG's WholeGraph storage uses a process group on one GPU too.
    with TemporaryDirectory(prefix="nedo-pyg-") as directory:
        rendezvous = (Path(directory) / "rendezvous").as_uri()
        torch.distributed.init_process_group("nccl", init_method=rendezvous, rank=0, world_size=1)
        try:
            init(world_rank=0, world_size=1, local_rank=0, local_size=1)
            try:
                yield
            finally:
                finalize()
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


def store_topology(graph):
    size = graph.row_ptr.numel() - 1
    destinations = torch.repeat_interleave(
        torch.arange(size, device=graph.row_ptr.device), graph.row_ptr.diff(),
        output_size=graph.neighbors.numel())
    # The sparse matrix's rows are the destination vertices.
    edge_index = DistMatrix(src=(graph.neighbors, destinations), device="cuda")
    edge_type = ("vertex", "adjacent", "vertex")
    store = GraphStore(location="cuda", backend="nccl")
    store.put_edge_index(edge_index, edge_type, "coo", False, (size, size))
    retrieved = store.get_edge_index(edge_type, "coo")
    # Sorting yields an owned copy and increasing column indices within each CSR row.
    rows, columns = retrieved
    linear = (rows * size + columns).sort().values
    sorted_edges = torch.stack((linear // size, linear % size))
    edges = EdgeIndex(sorted_edges, sparse_size=(size, size), sort_order="row")
    (row_ptr, neighbors), _ = edges.get_csr()
    return MeshGraph(neighbors, row_ptr)


class PyGSparseGraph(MeshGraph):
    def neighbor_mean(self, values):
        size = self.row_ptr.numel() - 1
        degree = self.row_ptr.diff().clamp_min(1)
        matrix = torch.sparse_csr_tensor(
            self.row_ptr, self.neighbors, values.new_ones(self.neighbors.shape), size=(size, size))
        return spmm(matrix, values, reduce="sum") / degree[:, None]

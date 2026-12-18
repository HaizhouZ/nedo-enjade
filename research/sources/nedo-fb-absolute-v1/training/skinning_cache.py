"""Precompute the affine joint regressor and replay fixed-size SMPL skinning."""
import torch


class _SkinningGraph:
    def __init__(self, body, garment, arguments, affine, stream):
        self.inputs = tuple(torch.empty_like(value) for value in arguments)
        self.graph = torch.cuda.CUDAGraph()
        rotations, translation, betas = self.inputs
        rest_joints, joint_shape = affine

        def deform():
            joints = rest_joints + joint_shape @ betas
            return body.deform_clip(garment, rotations, translation, betas, joints)

        torch._foreach_copy_(self.inputs, arguments)
        current = torch.cuda.current_stream(body.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            deform()
        current.wait_stream(stream)

        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = deform()

    def replay(self, arguments):
        torch._foreach_copy_(self.inputs, arguments)
        self.graph.replay()
        # Instances retain independent positions and body frames after graph replay.
        return tuple(output.clone() for output in self.outputs)


class SkinningCache:
    def __init__(self, device):
        self.stream = torch.cuda.Stream(device=device)
        self.affine = {}
        self.graphs = {}

    @torch.no_grad()
    def deform(self, body, garment, rotations, translation, betas):
        args = rotations, translation, betas
        key = garment.name, len(rotations)
        graph = self.graphs.get(key)
        if graph is None:
            affine = self.affine.get(garment.gender)
            if affine is None:
                basis = body.skin.shape[..., :betas.numel()].reshape(len(body.skin.vertices), -1)
                affine = (body.regressor @ body.skin.vertices,
                          (body.regressor @ basis).reshape(-1, 3, betas.numel()))
                self.affine[garment.gender] = affine
            graph = _SkinningGraph(body, garment, args, affine, self.stream)
            self.graphs[key] = graph
        return graph.replay(args)

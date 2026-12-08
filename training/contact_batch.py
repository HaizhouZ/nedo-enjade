"""Submit independent contact queries before collecting variable-length results."""
from dataclasses import replace

import torch

from nedo.collision.hash import Detector
from nedo.state import ContactSnapshot


class ContactBatch:
    def __init__(self):
        self.pending = {}

    def detect(self, solver, state, positions):
        detector = solver.detector
        if type(detector) is not Detector:
            return solver.detect(positions)
        # Each detector owns reusable query buffers. Collect them before reuse.
        if detector in self.pending:
            self.flush()
        reference = positions.detach().contiguous().clone()
        query = detector.get_query(reference.float(), solver.config.query_radius,
                                   detector.config.edge_eps, solver.config.cuda_graph)
        summary = query.run(reference)
        self.pending[detector] = state, query, summary
        return ContactSnapshot(reference, solver._empty_pairs)

    def flush(self):
        if not self.pending:
            return
        summaries = torch.stack([summary for _, _, summary in self.pending.values()]).tolist()
        for (detector, (state, query, _)), summary in zip(self.pending.items(), summaries):
            state.collision_snapshot = replace(
                state.collision_snapshot, contacts=detector.collect_pairs(query, summary),
            )
        self.pending.clear()

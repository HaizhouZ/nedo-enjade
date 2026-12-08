"""Use NeDO for the primal update in enjade's native cloth contact solver."""
import torch

from nedo.nn.network import MeshGraph


class EnjadePrimalUpdate:
    """Borrow the assembled contact RHS and write enjade's displacement buffer."""

    def __init__(self, simulation, network, edges, pinned, *, max_step, optimizer=None):
        if simulation.graph is not None or simulation.device_run is not None:
            raise ValueError("Install the learned update before capturing a simulation")
        if len(simulation._solvers) != 1:
            raise ValueError("The learned update currently supports one native world")
        self.owner = simulation._solvers[0]
        assembly = self.owner.assembly.data
        if assembly.bodies or assembly.is_mpm or assembly.solver_soft != assembly.geometry_n:
            raise ValueError("The learned update requires cloth-only solver degrees of freedom")
        if network.context_channels:
            raise ValueError("Use a nine-channel checkpoint with the assembled native RHS")
        self.network = network
        self.n = assembly.solver_soft
        if pinned.shape != (self.n,):
            raise ValueError("Pin mask must follow native vertex order")
        self.graph = MeshGraph.build(edges, self.n)
        self.pinned = pinned
        self.max_step = max_step
        self.optimizer = optimizer
        self.history = None
        self.previous_trial = None
        self.calls = 0
        self.owner.pcg.solve = self.propose

    def begin_frame(self):
        self.history = None
        self.previous_trial = None

    @torch.no_grad()
    def propose(self):
        from enjade.common import runtime as gpu

        if gpu.is_current_stream_capturing():
            raise RuntimeError("Use eager enjade stepping with the PyTorch primal update")
        assembly = self.owner.assembly.data
        device = self.pinned.device
        handle = gpu.current_stream().cuda_stream
        stream = torch.cuda.ExternalStream(handle, device=device) if handle else torch.cuda.default_stream(device)
        with torch.cuda.stream(stream):
            rhs = torch.from_dlpack(assembly.rhs).view(self.n, 3)
            trial = torch.from_dlpack(self.owner.integration.trial).view(self.n, 3)
            displacement = torch.from_dlpack(assembly.soft_result).view(self.n, 3)
            if self.history is None:
                self.history = self.network.initial_history(trial[None])
            else:
                # Native line search and DAT choose the accepted displacement.
                self.history.last_update = (trial - self.previous_trial)[None]
            with torch.set_grad_enabled(self.optimizer is not None):
                update, history = self.network(
                    gradient=-rhs[None], history=self.history, pinned=self.pinned, graph=self.graph,
                )
                update = update[0].masked_fill(self.pinned[:, None], 0)
                fraction = self.max_step / update.abs().amax().clamp_min(self.max_step)
                accepted = update * fraction
            if self.optimizer is not None:
                from training.enjade_matrix import apply_cloth_matrix

                # Gradient of the frozen enjade quadratic at the proposal.
                residual = apply_cloth_matrix(assembly, accepted.detach()) - rhs
                residual.masked_fill_(self.pinned[:, None], 0)
                self.optimizer.zero_grad(set_to_none=True)
                accepted.backward(residual / rhs.square().mean().sqrt().clamp_min(1e-6))
                self.optimizer.step()
            self.history = history.detach()
            self.history.log_scale = self.history.log_scale + fraction.log()
            displacement.copy_(accepted)
            self.previous_trial = trial.clone()
            self.calls += 1

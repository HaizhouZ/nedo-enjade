"""Per-world official adaptive trial for enjade, which uses z-up."""
import torch
from enjade.common.fields import Field
from enjade.model.data import TransitionPhase


class AdaptiveTrial:
    def __init__(self, owner, op, world):
        self.owner = owner
        self.op = op
        start = int(op.i[0, Field.old_q])
        self.old = op.s[0, start:start + op.N*3].view(-1, 3)[:op.n]
        self.velocity = torch.from_dlpack(world.velocity).view(-1, 3)[:op.n, 2]
        self.previous = self.velocity.clone()
        self.dt = op.free.dt
        gravity = torch.from_dlpack(owner.integration.gravity).reshape(-1, 3)[0]
        torch.testing.assert_close(gravity, gravity.new_tensor([0., 0., -9.81]))
        assert abs(self.dt.item() - 1/300) < 1.e-9
        self.max_drop = 9.81 / (300*300)
        self.drop = torch.empty_like(self.previous)

    def remember(self):
        # commit_frame replaces v_n with v_{n+1}. Preserve v_n independently.
        self.previous.copy_(self.velocity)

    def initialize(self, cold):
        if cold:
            self.remember()
        self.drop.copy_(((self.previous-self.velocity)*self.dt).clamp_(0., self.max_drop))
        # Only adjust free trial positions. The physical target already contains gravity.
        self.op.x[:self.op.n, 2].copy_(torch.addcmul(self.old[:, 2], self.velocity, self.dt)-self.drop)
        for call in self.owner.states[TransitionPhase.TRIAL_BIND]:
            call()

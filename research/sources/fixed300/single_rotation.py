"""Round-robin visits to three fixed-dt families with adaptive frame selection."""


class Rotation:
    def __init__(self, curriculum, state=None):
        self.c = curriculum
        self.human = [s for s in curriculum.sources if s.startswith("human")]
        self.cloth = [s for s in curriculum.sources if s not in self.human]
        assert len(self.cloth)==3 and not self.human
        if state is None:
            self.c.rng.shuffle(self.human)
            self.c.rng.shuffle(self.cloth)
            self.i = 0
            self.last = None
            self.pending = []
        else:
            for key in ("human", "cloth"):
                if sorted(state[key]) != sorted(getattr(self, key)):
                    raise ValueError("Rotation and corpus families differ")
            self.human = list(state["human"])
            self.cloth = list(state["cloth"])
            self.i = state["i"]
            self.last = state["last"]
            self.pending = list(state["pending"])
        self.slots = [(key,8) for key in self.cloth]

    def state(self):
        return dict(
            human=self.human.copy(),
            cloth=self.cloth.copy(),
            i=self.i,
            last=self.last,
            pending=self.pending.copy(),
        )

    def peek(self):
        """Return family and remaining 50-correction rollouts, without consuming a slot."""
        if not self.pending:
            key, n = self.slots[self.i]
            after = self.slots[(self.i + 1) % len(self.slots)][0]
            if key is None:
                families = self.human if n == 4 else self.cloth
                pool = [s for s in families if s not in (self.last, after)]
                key = self.c.rng.choices(pool, [self.c.weight(s) for s in pool])[0]
            self.pending = [key, n]
        return tuple(self.pending)

    def advance(self):
        self.pending[1] -= 1
        if not self.pending[1]:
            self.last = self.pending[0]
            self.pending = []
            self.i = (self.i + 1) % len(self.slots)

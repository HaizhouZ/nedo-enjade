from enjade.common import runtime as gpu
import torch, sys

c = gpu.cudart
chunks = []
scratch = {}
streams = []
backing = []
cap = 64 << 20


class Area:
    def __init__(self):
        self.blocks = []
        self.left = 16 << 30
        self.host = []
        self.count = {}
        self.saved = []

    def mark(self):
        return self.left, self.index, self.count.copy(), len(self.saved)

    def rollback(self, mark):
        self.left, self.index, self.count, n = mark
        del self.saved[n:]

    def __enter__(self):
        old = self.old = gpu._Allocation
        area = self

        class Alloc(old):
            def __init__(self, nbytes, device, *, sparse=False):
                if device.kind != "cuda":
                    super().__init__(nbytes, device, sparse=sparse)
                    return
                size = (nbytes + 255) // 256 * 256
                frame = sys._getframe(2)
                scratch_only = (
                    frame.f_code.co_filename.endswith("/contact/data.py")
                    and frame.f_code.co_name
                    in ("allocate_refinement_storage", "allocate_pages")
                    and frame.f_lineno in (44, 45, 46, 47, 48, 96, 97)
                )
                if sparse or scratch_only:
                    key = (frame.f_code.co_filename, frame.f_lineno)
                    i = area.count.get(key, 0)
                    area.count[key] = i + 1
                    if (key, i) not in scratch:
                        scratch[key, i] = old(max(size, 1 << 30), device, sparse=True)
                    buffer = scratch[key, i]
                    assert size <= buffer.nbytes
                    self.address = buffer.address
                    if scratch_only:
                        pass
                    elif "contact/data.py" in key[0] and "ni" in frame.f_locals:
                        area.saved.append((self.address, frame.f_locals["ni"] * 4))
                    elif "spatial.py" not in key[0] and "bsr/step.py" not in key[0]:
                        raise RuntimeError(key)
                else:
                    if not chunks:
                        chunks.append(old(16 << 30, device, sparse=True))
                    assert size <= area.left, (size, area.left)
                    self.address = chunks[0].address + (16 << 30) - area.left
                    area.left -= size
                self.device = device
                self.nbytes = nbytes
                self.host = None
                self.pool = area

            def __del__(self):
                pass

        self.original_stream = gpu.Stream
        self.index = 0

        def rent(*args, **kw):
            if args or kw:
                return area.original_stream(*args, **kw)
            if area.index == len(streams):
                streams.append(area.original_stream())
            st = streams[area.index]
            area.index += 1
            return st

        gpu.Stream = rent
        gpu._Allocation = Alloc
        return self

    def __exit__(self, *a):
        gpu._Allocation = self.old
        gpu.Stream = self.original_stream

    def release(self):
        # All D2H/H2D transfers have completed before a physical batch expires.
        backing.extend(h for _, n, h in self.host if n == cap)
        self.host.clear()

    def park(self, mode):
        if not self.host:
            assert not mode
            self.blocks = [(chunks[0], False)]
            size = (16 << 30) - self.left
            self.host = [
                (
                    x,
                    n,
                    backing.pop()
                    if n == cap and backing
                    else torch.empty(n, dtype=torch.uint8, pin_memory=True),
                )
                for x, n in (
                    [
                        (chunks[0].address + i, min(cap, size - i))
                        for i in range(0, size, cap)
                    ]
                    + self.saved
                )
            ]
        stream = torch.cuda.current_stream()
        k = c.cudaMemcpyKind
        for x, n, h in self.host:
            dst, src, kind = (
                (x, h.data_ptr(), k.cudaMemcpyHostToDevice)
                if mode
                else (h.data_ptr(), x, k.cudaMemcpyDeviceToHost)
            )
            gpu._cuda(c.cudaMemcpyAsync, dst, src, n, kind, stream.cuda_stream)
        stream.synchronize()

import fb
import sys
rotate=fb.Pool.rotate
def fixed(self):
    self.queue=[sys.argv[3]]
    rotate(self)
    self.until=10**6
fb.Pool.rotate=fixed
fb.main()

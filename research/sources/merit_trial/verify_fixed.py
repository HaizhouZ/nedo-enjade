"""The local merit and its derivative must not need either anchor."""
from check import *
for r in (5,15):
    a=th.load(here/f'frame900-{r}.pt',map_location='cpu',weights_only=False)
    dx=a['dx'][0].double().requires_grad_()
    def run():
        loss=Replay(a).merit(dx)
        return loss.detach(),th.autograd.grad(loss,dx)[0]
    before=run()
    for state in ('pre','post'):
        del a[state]['anchor']
    after=run()
    for v,w in zip(before,after):
        th.testing.assert_close(v,w,rtol=0.,atol=0.)
    print(r,'unchanged merit and gradient after removing anchors')

from .protocol import CONFIG, read
from .gain import MultiplicativeGNN


def build_model(device, checkpoint=None):
    if CONFIG.probe == "base":
        net = MultiplicativeGNN()
    else:
        from .variants import Variant

        net = Variant(CONFIG.probe)
    net = net.to(device)
    if checkpoint is not None:
        net.load_state_dict(checkpoint["network"], strict=True)
    return net


def load_eval(path, device="cuda", legacy=False):
    checkpoint = read(path, legacy=legacy)
    return build_model(device, checkpoint).eval(), checkpoint["step"]

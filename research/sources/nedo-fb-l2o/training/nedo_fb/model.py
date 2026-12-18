from .protocol import CONFIG, read
from .policy import Policy


def make(kind):
    assert kind == CONFIG.probe
    return Policy(CONFIG.width)


def build_model(device, checkpoint=None):
    net = make(CONFIG.probe).to(device)
    if checkpoint is not None:
        net.load_state_dict(checkpoint["network"], strict=True)
    return net


def load_eval(path, device="cuda", legacy=False):
    checkpoint = read(path, legacy=legacy)
    return build_model(device, checkpoint).eval(), checkpoint["step"]

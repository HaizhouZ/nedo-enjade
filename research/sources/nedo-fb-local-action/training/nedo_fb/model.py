from .protocol import CONFIG, read
from .action import ActionGNN, VectorAction


def build_model(device, checkpoint=None):
    net = (
        VectorAction()
        if CONFIG.probe == "vector"
        else ActionGNN(anchored=CONFIG.probe == "anchored")
    )
    net = net.to(device)
    if checkpoint is not None:
        net.load_state_dict(checkpoint["network"], strict=True)
    return net


def load_eval(path, device="cuda", legacy=False):
    checkpoint = read(path, legacy=legacy)
    return build_model(device, checkpoint).eval(), checkpoint["step"]

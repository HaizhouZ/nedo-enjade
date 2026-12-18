from .protocol import CONFIG, read
from .completion import Completion
from .action import SharedAction, SharedVector


def make(probe):
    if probe == "shared":
        return SharedAction()
    if probe == "shared_vector":
        return SharedVector()
    return Completion(probe)


def build_model(device, checkpoint=None):
    net = make(CONFIG.probe)
    net = net.to(device)
    if checkpoint is not None:
        net.load_state_dict(checkpoint["network"], strict=True)
    return net


def load_eval(path, device="cuda", legacy=False):
    checkpoint = read(path, legacy=legacy)
    return build_model(device, checkpoint).eval(), checkpoint["step"]

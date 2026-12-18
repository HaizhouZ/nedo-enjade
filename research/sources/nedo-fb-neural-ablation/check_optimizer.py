import torch
from training.nedo_fb.policy import Policy
from training.nedo_fb import optim
from training.nedo_fb.protocol import CONFIG as cfg

torch.manual_seed(317)
device = torch.device("cuda:0")
network, ref = Policy().to(device), Policy().to(device)
ref.load_state_dict(network.state_dict())
opt = optim.GraphedOptimizers(optim.build_optimizers(network, cfg), network, device, 8)
other = optim.build_optimizers(ref, cfg)
for p in network.parameters():
    p.grad = torch.zeros_like(p)
for k in range(24):
    rate = 1e-4 if k < 15 else 1e-5
    opt.set_lr(rate)
    for v in other.values():
        for group in v.param_groups:
            group["lr"] = rate
    for p, r in zip(network.parameters(), ref.parameters()):
        gradient = torch.randn_like(p)
        r.grad = gradient / 8.0
        p.grad.copy_(gradient)
    opt.step([p.grad for p in network.parameters()], 8)
    for v in other.values():
        v.step()
    if k in (0, 1, 2, 4, 10, 14, 16, 23):
        print(
            k,
            "max abs difference by parameter",
            *[
                f"{float((r.detach() - p.detach()).abs().max()):.2e}"
                for p, r in zip(network.parameters(), ref.parameters())
            ],
        )
print("state", int(opt.optimizers["adamw"].state[network.edge.bias]["step"]))

import torch

def make_mlp(layers: list[int]):
    mlp = []
    for i in range(len(layers) - 1):
        mlp.append(torch.nn.Linear(layers[i], layers[i + 1]))
        if i < len(layers) - 2:
            mlp.append(torch.nn.SiLU())
    return torch.nn.Sequential(*mlp)
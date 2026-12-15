from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    def __init__(self, d=64, h=128, out=16):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, out)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))

from torch import nn
from torch.nn import functional as F


# Residual Convolution Block
class PolicyBlock(nn.Module):
    
    def __init__(self, in_channels, out_channels, device):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, device=device, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels, device=device)

        self.conv2 = nn.Conv2d(in_channels, out_channels, 3, padding=1, device=device, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels, device=device)

        # 1x1 kernel to mix the channels
        self.conv3 = nn.Conv2d(in_channels, out_channels, 1, padding=0, device=device)


    def forward(self, X):
        # first convolution
        Y = F.relu(self.bn1(self.conv1(X)))

        # second convoultion add the idenitity before activation
        Y = self.bn2(self.conv2(Y))
        # 1x1 kenrel to mix the channels
        Y = self.conv3(Y)
        Y += X

        return F.relu(Y)



class GoNetwork(nn.Module):

    def gen_stem(self, num_channels, device):
        return nn.Sequential(
            nn.Conv2d(2, num_channels, kernel_size=5, stride=1, padding=2, device=device, bias=False),
            nn.BatchNorm2d(num_channels, device=device),
            nn.ReLU())

    
    def __init__(self, device, num_channels = 16, depth = 32):
        super().__init__()
        self.stem = self.gen_stem(num_channels, device)
        
        stages = []
        for _ in range(depth):
            stages.append(PolicyBlock(num_channels, num_channels, device))

        self.body = nn.Sequential(*stages)

        self.value_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_channels * 81, 1, device=device),
        )
        self.policy_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_channels * 81, 82, device=device),
        )

    def forward(self, X):
        Y = self.stem(X)
        Y = self.body(Y)
        return (self.value_head(Y), self.policy_head(Y))

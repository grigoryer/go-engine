from torch import nn
from torch.nn import functional as F

if __package__ == "models":
    from constants import BOARD_SIZE, BODY_KERNEL_SIZES, CONV_BIAS, DEPTH, HIDDEN_CHANNELS, INPUT_CHANNELS, STEM_KERNEL_SIZE
else:
    from ..constants import BOARD_SIZE, BODY_KERNEL_SIZES, CONV_BIAS, DEPTH, HIDDEN_CHANNELS, INPUT_CHANNELS, STEM_KERNEL_SIZE


# Residual Convolution Block
class PolicyBlock(nn.Module):
    
    def __init__(self, in_channels, out_channels, device):
        super().__init__()

        k1, k2, k3 = BODY_KERNEL_SIZES
        self.conv1 = nn.Conv2d(in_channels, out_channels, k1, padding=k1 // 2, device=device, bias=CONV_BIAS)
        self.bn1 = nn.BatchNorm2d(out_channels, device=device)

        self.conv2 = nn.Conv2d(in_channels, out_channels, k2, padding=k2 // 2, device=device, bias=CONV_BIAS)
        self.bn2 = nn.BatchNorm2d(out_channels, device=device)

        # 1x1 kernel to mix the channels
        self.conv3 = nn.Conv2d(in_channels, out_channels, k3, padding=k3 // 2, device=device, bias=CONV_BIAS)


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
            nn.Conv2d(INPUT_CHANNELS, num_channels, kernel_size=STEM_KERNEL_SIZE, stride=1,
                      padding=STEM_KERNEL_SIZE // 2, device=device, bias=CONV_BIAS),
            nn.BatchNorm2d(num_channels, device=device),
            nn.ReLU())

    
    def __init__(self, device, num_channels = HIDDEN_CHANNELS, depth = DEPTH):
        super().__init__()
        self.stem = self.gen_stem(num_channels, device)
        
        stages = []
        for _ in range(depth):
            stages.append(PolicyBlock(num_channels, num_channels, device))

        self.body = nn.Sequential(*stages)

        self.value_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_channels * BOARD_SIZE ** 2, 1, device=device),
        )
        self.policy_head = nn.Sequential(
            nn.Conv2d(num_channels, 2, 1, bias=False, device=device),
            nn.BatchNorm2d(2, device=device),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * BOARD_SIZE ** 2, BOARD_SIZE ** 2 + 1, device=device),
        )

    def forward(self, X):
        Y = self.stem(X)
        Y = self.body(Y)
        return (self.value_head(Y), self.policy_head(Y))

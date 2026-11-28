import torch
import torch.nn as nn


class HCSM(nn.Module):

    def __init__(self, in_channels, out_channels, n=1, shortcut=True, groups=1, bias=False, act='silu'):
        super(HCSM, self).__init__()

        mid_channels = out_channels // 4

        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU() if act == 'silu' else nn.ReLU(inplace=True)
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 5, 1, 2, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU() if act == 'silu' else nn.ReLU(inplace=True)
        )
        self.conv7 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 7, 1, 3, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU() if act == 'silu' else nn.ReLU(inplace=True)
        )

        total_channels = in_channels + mid_channels * 3
        serial_mid = total_channels // 2

        self.serial = nn.Sequential(
            nn.Conv2d(total_channels, serial_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(serial_mid),
            nn.SiLU() if act == 'silu' else nn.ReLU(inplace=True),

            nn.Conv2d(serial_mid, serial_mid, 3, 1, 1, bias=False),
            nn.BatchNorm2d(serial_mid),
            nn.SiLU() if act == 'silu' else nn.ReLU(inplace=True),

            nn.Conv2d(serial_mid, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU() if act == 'silu' else nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x3 = self.conv3(x)
        x5 = self.conv5(x)
        x7 = self.conv7(x)
        x_parallel = torch.cat([x, x3, x5, x7], dim=1)
        out = self.serial(x_parallel)
        return out


if __name__ == "__main__":
    x = torch.randn(2, 64, 128, 128)
    m = HCSM(64, 64)
    y = m(x)
    print(y.shape)  


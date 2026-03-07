"""
U-Net Model - For ink photo to clean line drawing conversion.
Without GAN, only U-Net encoder-decoder + skip connections.
"""

import torch
import torch.nn as nn


class UNetDown(nn.Module):
    """U-Net encoder block: Conv -> BatchNorm -> LeakyReLU"""

    def __init__(self, in_channels, out_channels, normalize=True):
        super().__init__()
        layers = [nn.Conv2d(in_channels, out_channels, 4,
                            stride=2, padding=1, bias=False)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class UNetUp(nn.Module):
    """U-Net decoder block: ConvTranspose -> BatchNorm -> ReLU (+ skip connection)"""

    def __init__(self, in_channels, out_channels, dropout=False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, 4,
                               stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.model = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = self.model(x)
        return torch.cat([x, skip], dim=1)


class UNet(nn.Module):
    """
    U-Net model (without GAN, direct image-to-image translation).
    Input: 3-channel ink photo (256x256)
    Output: 1-channel grayscale mask (256x256)
    """

    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()

        # Encoder (downsampling)
        self.down1 = UNetDown(in_channels, 64, normalize=False)  # 128x128
        self.down2 = UNetDown(64, 128)                            # 64x64
        self.down3 = UNetDown(128, 256)                           # 32x32
        self.down4 = UNetDown(256, 512)                           # 16x16
        self.down5 = UNetDown(512, 512)                           # 8x8
        self.down6 = UNetDown(512, 512)                           # 4x4
        self.down7 = UNetDown(512, 512)                           # 2x2
        self.down8 = UNetDown(512, 512, normalize=False)          # 1x1

        # Decoder (upsampling + skip connections)
        self.up1 = UNetUp(512, 512, dropout=True)    # 2x2   -> cat -> 1024
        self.up2 = UNetUp(1024, 512, dropout=True)   # 4x4   -> cat -> 1024
        self.up3 = UNetUp(1024, 512, dropout=True)   # 8x8   -> cat -> 1024
        self.up4 = UNetUp(1024, 512)                 # 16x16 -> cat -> 1024
        self.up5 = UNetUp(1024, 256)                 # 32x32 -> cat -> 512
        self.up6 = UNetUp(512, 128)                  # 64x64 -> cat -> 256
        self.up7 = UNetUp(256, 64)                   # 128x128 -> cat -> 128

        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, 4, stride=2, padding=1),
            nn.Sigmoid(),  # Output in [0, 1] range (black-white binary)
        )

    def forward(self, x):
        # Encoder
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)

        # Decoder + skip connections
        u1 = self.up1(d8, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)

        return self.final(u7)


def init_weights(model, init_type="normal", gain=0.02):
    """Initialize weights (normal distribution)"""

    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, "weight") and classname.find("Conv") != -1:
            if init_type == "normal":
                nn.init.normal_(m.weight.data, 0.0, gain)
            elif init_type == "xavier":
                nn.init.xavier_normal_(m.weight.data, gain=gain)
        elif classname.find("BatchNorm2d") != -1:
            nn.init.normal_(m.weight.data, 1.0, gain)
            nn.init.constant_(m.bias.data, 0.0)

    model.apply(init_func)
    return model


def build_unet(in_channels=3, out_channels=1):
    return init_weights(UNet(in_channels, out_channels))

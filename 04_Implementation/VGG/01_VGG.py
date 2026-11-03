"""
VGG Architecture.
This code is implemented from the Aladdin Persson. 
This code can generate different VGG architectures.
"""

import torch
import torch.nn as nn

VGG16 = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M']
# Numbers are the output size, 'M' represents max-pooling.
# Then flatten and 512x512x10 Linear Layers

class VGG(nn.Module):
    def __init__(self, vgg_architecture: list = [], in_channels: int = 3, num_classes: int = 10):
        super(VGG, self).__init__()
        self.in_channels = in_channels
        self.conv_layers = self.create_conv_layers(vgg_architecture)

        self.fcn_layers = nn.Sequential(
            nn.Linear(512 * 1 * 1, 512), # 32 / (2**5) = 1 We have 5 max pool (max pool halves the size) (32 = original image size) (512 = our choice)
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.reshape(x.shape[0], -1) # We flatten it to get 512 one-dimeonsional vector
        x = self.fcn_layers(x)

        return x

    def create_conv_layers(self, architecture):
        layers = []
        in_channels = self.in_channels

        for x in architecture:
            if type(x) == int:
                out_channels = x
                layers += [nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(3,3), stride=(1,1), padding=(1,1)), nn.BatchNorm2d(x), nn.ReLU()] # In the original VGG paper, there is not Batch Normalization, but here we apply it to improve the performance.

                in_channels = x
            elif x == 'M':
                layers += [nn.MaxPool2d(kernel_size=(2,2), stride=(2,2))]

        return nn.Sequential(*layers)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VGG(VGG16, in_channels=3, num_classes=10).to(device)
    x = torch.randn(1, 3, 32, 32).to(device) # A random data (image representation) a single 3 channel image with size 32 x 32
    print(model(x).shape)
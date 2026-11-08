import torch
import torch.nn as nn

class InceptionNet(nn.Module):
    def __init__(self, in_channels = 3, num_classes = 1000):
        super(InceptionNet, self).__init__()

        self.beginning = nn.Sequential(
            ConvBlock(in_channels=in_channels, out_channels=64, kernel_size =(7, 7), stride = (2, 2), padding = (3, 3)),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            ConvBlock(64, 192, kernel_size = 3, stride = 1, padding = 1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.inception3 = nn.Sequential(
            InceptionBlock(192, 64, 96, 128, 16, 32, 32),
            InceptionBlock(256, 128, 128, 192, 32, 96, 64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.inception4 = nn.Sequential(
            InceptionBlock(480, 192, 96, 208, 16, 48, 64),
            InceptionBlock(512, 160, 112, 224, 24, 64, 64),
            InceptionBlock(512, 128, 128, 256, 24, 64, 64),
            InceptionBlock(512, 112, 144, 288, 32, 64, 64),
            InceptionBlock(528, 256, 160, 320, 32, 128, 128),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.inception5 = nn.Sequential(
            InceptionBlock(832, 256, 160, 320, 32, 128, 128),
            InceptionBlock(832, 384, 192, 384, 48, 128, 128)
        )

        self.end = nn.Sequential(
            nn.AvgPool2d(kernel_size=7, stride=1),
            nn.Flatten(),
            nn.Dropout(p = 0.4),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.beginning(x)
        x = self.inception3(x)
        x = self.inception4(x)
        x = self.inception5(x)
        x = self.end(x)

        return x

class InceptionBlock(nn.Module):
    def __init__(self, in_channels, out_1x1, red_3x3, out_3x3, red_5x5, out_5x5, out_1x1pool):
        super(InceptionBlock, self).__init__()

        self.branch_1 = ConvBlock(in_channels, out_1x1, kernel_size = 1)
        self.branch_2 = nn.Sequential(
            ConvBlock(in_channels, red_3x3, kernel_size = 1),
            ConvBlock(red_3x3, out_3x3, kernel_size = 3, padding = 1)
        )
        self.branch_3 = nn.Sequential(
            ConvBlock(in_channels, red_5x5, kernel_size = 1),
            ConvBlock(red_5x5, out_5x5, kernel_size = 5, padding = 2)
        )
        self.branch_4 = nn.Sequential(
            nn.MaxPool2d(kernel_size = 3, stride=1, padding=1),
            ConvBlock(in_channels, out_1x1pool, kernel_size = 1)
        )

    def forward(self, x):
        # N x filters x 28 x 28
        return torch.cat([self.branch_1(x), self.branch_2(x), self.branch_3(x), self.branch_4(x)], 1)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, **kwargs):
        super(ConvBlock, self).__init__()
        self.relu = nn.ReLU()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, **kwargs)
        self.batchnorm = nn.BatchNorm2d(out_channels) # not in the paper but improves the performance

    def forward(self, x):
        return self.relu(self.batchnorm(self.conv(x)))

if __name__ == "__main__":
    x = torch.randn(3, 3, 224, 224)
    model = InceptionNet()
    print(model(x).shape)
"""
LeNet Architecture.
This code is implemented from the Aladdin Persson. 

LeNet Architecture:
- 1 x 32 x 32 Input
- (5 x 5), s=1, p=0 Conv
- s=2, p=0 Average Pooling
- (5 x 5), s=1, p=0 Conv
- s=2, p=0 Average Pooling
- (5 x 5) to 120 channels Conv
- Linear 120 -> 84
- Linear 84 -> 10

The original LeNet architecture uses Tanh and Sigmoid activation functions. We are going to use ReLU instead.
"""

import torch
import torch.nn as nn

class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()

        # ReLU and Average Pooling
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))

        # Convolution Layers
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=(5, 5), stride=(1, 1), padding=(0, 0))
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=(5, 5), stride=(1, 1), padding=(0, 0))
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=120, kernel_size=(5, 5), stride=(1, 1), padding=(0, 0))

        # Linear Fully Connected Layers
        self.linear1 = nn.Linear(120, 84)
        self.linear2 = nn.Linear(84, 10)

    def forward(self, x):
        # Convolution layers
        x = self.relu(self.conv1(x))
        x = self.pool(x)

        x = self.relu(self.conv2(x))
        x = self.pool(x)

        x = self.relu(self.conv3(x)) # num_examples x 120 x 1 x 1 --> num_examples x 120
        x = x.reshape(x.shape[0], -1)

        x = self.relu(self.linear1(x))
        x = self.linear2(x)

        return x
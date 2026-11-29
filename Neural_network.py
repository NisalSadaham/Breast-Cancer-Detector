#defined the neural network of the model
from torch import nn

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(in_features=30, out_features=16)
        self.relu1 = nn.ReLU()
        self.layer2 = nn.Linear(in_features=16, out_features=8)
        self.relu2 = nn.ReLU()
        self.layer3 = nn.Linear(in_features=8,out_features=1)
    def forward(self, x):
        z1 = self.layer1(x)
        a1 = self.relu1(z1)
        z2 = self.layer2(a1)
        a2 = self.relu2(z2)
        output = self.layer3(a2)
        return output

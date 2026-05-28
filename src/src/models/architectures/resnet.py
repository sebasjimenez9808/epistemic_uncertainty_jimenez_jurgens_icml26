import torch
import torch.nn as nn
from torchvision import models


class Resnet(nn.Module):
    """
    resnet18 model with a linear layer at the end.
    """

    def __init__(
        self, output_dim: int, version="18", pretrained=True, dropout: float = 0.0
    ):
        super().__init__()
        # load pretrained resnet model
        if version == "18":
            self.model = models.resnet18(pretrained=pretrained)
        elif version == "34":
            self.model = models.resnet34(pretrained=pretrained)
        elif version == "50":
            self.model = models.resnet50(pretrained=pretrained)
        self.model.layer1 = nn.Sequential(self.model.layer1, nn.Dropout2d(dropout))
        self.model.layer2 = nn.Sequential(self.model.layer2, nn.Dropout2d(dropout))
        self.model.layer3 = nn.Sequential(self.model.layer3, nn.Dropout2d(dropout))
        self.model.layer4 = nn.Sequential(self.model.layer4, nn.Dropout2d(dropout))
        self.model.avgpool = nn.AdaptiveAvgPool2d(1)
        self.model.fc = nn.Linear(self.model.fc.in_features, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

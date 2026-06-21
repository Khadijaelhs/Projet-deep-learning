"""
Réseau de Neurones Convolutionnel (CNN) pour Fashion-MNIST
Architecture inspirée de LeNet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class CNN(nn.Module):
    """
    CNN pour classification d'images
    Architecture: Conv2D -> ReLU -> MaxPool -> Conv2D -> ReLU -> MaxPool -> Flatten -> FC
    """
    
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        
        # Bloc convolutionnel 1
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding=1
        )
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bloc convolutionnel 2
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bloc convolutionnel 3 (optionnel)
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1
        )
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Calcul de la taille après convolutions
        # Après 3 max-poolings de stride 2: 28 -> 14 -> 7 -> 3
        self.fc_input_size = 128 * 3 * 3
        
        # Couches fully connected
        self.fc1 = nn.Linear(self.fc_input_size, 256)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, num_classes)
    
    def forward(self, x):
        """
        Propagation avant
        
        Args:
            x: tenseur d'entrée de forme (batch, 1, 28, 28)
        
        Retourne:
            logits: tenseur de forme (batch, 10)
        """
        # Bloc 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        
        # Bloc 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        
        # Bloc 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool3(x)
        
        # Aplatissement
        x = x.view(x.size(0), -1)
        
        # Fully connected
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

class SimpleCNN(nn.Module):
    """
    Version simplifiée du CNN (plus rapide)
    """
    
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# Test du modèle
if __name__ == "__main__":
    model = CNN()
    print("Structure du CNN:")
    print(model)
    
    # Test forward
    x = torch.randn(32, 1, 28, 28)
    output = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Afficher le nombre de paramètres
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nNombre total de paramètres: {total_params:,}")
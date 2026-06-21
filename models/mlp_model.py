"""
Perceptron Multi-Couches (MLP) pour Fashion-MNIST
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class MLP(nn.Module):
    """
    MLP avec couches fully connected
    Architecture: 784 -> hidden1 -> hidden2 -> 10
    """
    
    def __init__(self, input_size=28*28, hidden_sizes=None, num_classes=10):
        super(MLP, self).__init__()
        
        if hidden_sizes is None:
            hidden_sizes = config.MLP_HIDDEN_SIZES
        
        self.input_size = input_size
        self.num_classes = num_classes
        
        # Construction des couches
        layers = []
        
        # Première couche
        layers.append(nn.Linear(input_size, hidden_sizes[0]))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(0.2))
        
        # Deuxième couche
        layers.append(nn.Linear(hidden_sizes[0], hidden_sizes[1]))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(0.2))
        
        # Couche de sortie
        layers.append(nn.Linear(hidden_sizes[1], num_classes))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Propagation avant
        
        Args:
            x: tenseur d'entrée de forme (batch, 784)
        
        Retourne:
            logits: tenseur de forme (batch, 10)
        """
        # Aplatir si nécessaire
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        
        return self.network(x)

class MLPSequential(nn.Module):
    """
    Version avec nn.Sequential uniquement (sans classe personnalisée)
    """
    
    @staticmethod
    def create():
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )

# Test du modèle
if __name__ == "__main__":
    model = MLP()
    print("Structure du MLP:")
    print(model)
    
    # Test forward
    x = torch.randn(32, 784)
    output = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Afficher le nombre de paramètres
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nNombre total de paramètres: {total_params:,}")
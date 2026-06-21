"""
Réseau Récurrent (RNN/LSTM/GRU) pour Fashion-MNIST
Traitement de l'image comme une séquence de lignes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class RNNClassifier(nn.Module):
    """
    Classifieur avec RNN simple
    Chaque ligne de l'image (28 pixels) est un pas de temps
    """
    
    def __init__(self, input_size=28, hidden_size=128, num_layers=2, num_classes=10, dropout=0.2):
        super(RNNClassifier, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # RNN simple
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            nonlinearity='tanh'
        )
        
        # Classifieur
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Propagation avant
        
        Args:
            x: tenseur d'entrée de forme (batch, 1, 28, 28)
        
        Retourne:
            logits: tenseur de forme (batch, 10)
        """
        batch_size = x.size(0)
        
        # Reshape: (batch, 28, 28) -> chaque ligne est un pas de temps
        x = x.squeeze(1)  # Supprime le canal: (batch, 28, 28)
        
        # RNN
        # Sortie: (batch, seq_len=28, hidden_size)
        rnn_out, hidden = self.rnn(x)
        
        # Prendre la dernière sortie
        last_output = rnn_out[:, -1, :]
        
        # Classification
        output = self.dropout(last_output)
        output = self.classifier(output)
        
        return output

class LSTMClassifier(nn.Module):
    """
    Classifieur avec LSTM
    Meilleure gestion des dépendances longues
    """
    
    def __init__(self, input_size=28, hidden_size=128, num_layers=2, num_classes=10, dropout=0.2):
        super(LSTMClassifier, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Classifieur
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Propagation avant avec LSTM
        """
        batch_size = x.size(0)
        
        # Reshape: (batch, 28, 28)
        x = x.squeeze(1)
        
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Prendre la dernière sortie
        last_output = lstm_out[:, -1, :]
        
        # Classification
        output = self.dropout(last_output)
        output = self.classifier(output)
        
        return output

class GRUClassifier(nn.Module):
    """
    Classifieur avec GRU
    Compromis entre RNN simple et LSTM
    """
    
    def __init__(self, input_size=28, hidden_size=128, num_layers=2, num_classes=10, dropout=0.2):
        super(GRUClassifier, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # GRU
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Bidirectional GRU (optionnel)
        # self.gru = nn.GRU(..., bidirectional=True)
        # self.classifier = nn.Linear(hidden_size * 2, num_classes)
        
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = x.squeeze(1)
        gru_out, hidden = self.gru(x)
        last_output = gru_out[:, -1, :]
        output = self.dropout(last_output)
        output = self.classifier(output)
        return output

# Test des modèles
if __name__ == "__main__":
    x = torch.randn(32, 1, 28, 28)
    
    rnn_model = RNNClassifier()
    lstm_model = LSTMClassifier()
    gru_model = GRUClassifier()
    
    print("RNN output shape:", rnn_model(x).shape)
    print("LSTM output shape:", lstm_model(x).shape)
    print("GRU output shape:", gru_model(x).shape)
    
    # Comparaison des paramètres
    print(f"\nRNN parameters: {sum(p.numel() for p in rnn_model.parameters()):,}")
    print(f"LSTM parameters: {sum(p.numel() for p in lstm_model.parameters()):,}")
    print(f"GRU parameters: {sum(p.numel() for p in gru_model.parameters()):,}")
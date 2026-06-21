"""
Fonctions d'entraînement et de validation
"""

import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
import config

def train_one_epoch(model, train_loader, criterion, optimizer, device, model_type='cnn'):
    """
    Entraîne le modèle pendant une époque
    
    Args:
        model: modèle PyTorch
        train_loader: DataLoader d'entraînement
        criterion: fonction de perte
        optimizer: optimiseur
        device: 'cuda' ou 'cpu'
        model_type: 'mlp', 'cnn', 'rnn' (pour l'adaptation des données)
    
    Retourne:
        avg_loss: perte moyenne sur l'époque
        accuracy: précision moyenne sur l'époque
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    # Barre de progression
    pbar = tqdm(train_loader, desc="Training")
    
    for images, labels in pbar:
        # Transfert sur device
        images = images.to(device)
        labels = labels.to(device)
        
        # Adaptation pour MLP
        if model_type == 'mlp':
            images = images.view(images.size(0), -1)
        # Adaptation pour RNN
        elif model_type == 'rnn':
            images = images.squeeze(1) if images.dim() > 3 else images
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping pour RNN
        if model_type == 'rnn':
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Statistiques
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Mise à jour de la barre
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{100.*correct/total:.2f}%'
        })
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy

def validate(model, val_loader, criterion, device, model_type='cnn'):
    """
    Validation du modèle
    
    Retourne:
        val_loss: perte sur validation
        val_accuracy: précision sur validation
    """
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validating"):
            images = images.to(device)
            labels = labels.to(device)
            
            if model_type == 'mlp':
                images = images.view(images.size(0), -1)
            elif model_type == 'rnn':
                images = images.squeeze(1) if images.dim() > 3 else images
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    avg_loss = total_loss / len(val_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy

def train_model(model, train_loader, val_loader, epochs, learning_rate, device, model_type='cnn'):
    """
    Fonction complète d'entraînement
    
    Retourne:
        history: dictionnaire avec les historiques de loss et accuracy
        model: modèle entraîné
    """
    model = model.to(device)
    
    # Fonction de perte
    criterion = nn.CrossEntropyLoss()
    
    # Optimiseur
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Scheduleur (réduction du learning rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=3, factor=0.5
    )
    
    # Historique
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0
    
    print(f"\n{'='*50}")
    print(f"Début de l'entraînement du {model_type.upper()}")
    print(f"Device: {device}")
    print(f"Learning rate: {learning_rate}")
    print(f"Epochs: {epochs}")
    print(f"{'='*50}\n")
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        
        # Entraînement
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, model_type
        )
        
        # Validation
        val_loss, val_acc = validate(model, val_loader, criterion, device, model_type)
        
        # Sauvegarde de l'historique
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Mise à jour du scheduler
        scheduler.step(val_loss)
        
        # Affichage
        print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Sauvegarde du meilleur modèle
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'model_type': model_type
            }, f'best_{model_type}_model.pth')
            print(f"✓ Meilleur modèle sauvegardé (Val Acc: {val_acc:.2f}%)")
    
    print(f"\n{'='*50}")
    print(f"Entraînement terminé!")
    print(f"Meilleure validation accuracy: {best_val_acc:.2f}%")
    print(f"{'='*50}")
    
    return model, history
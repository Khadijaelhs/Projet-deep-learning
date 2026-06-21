"""
Fonctions d'évaluation et de comparaison
"""

import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import config

def evaluate_model(model, test_loader, device, model_type='cnn'):
    """
    Évalue le modèle sur le jeu de test
    
    Retourne:
        accuracy: précision sur le test
        predictions: liste des prédictions
        true_labels: liste des vraies étiquettes
    """
    model.eval()
    model = model.to(device)
    
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            if model_type == 'mlp':
                images = images.view(images.size(0), -1)
            elif model_type == 'rnn':
                images = images.squeeze(1) if images.dim() > 3 else images
            
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = 100. * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    
    return accuracy, all_predictions, all_labels

def get_classification_report(model, test_loader, device, model_type='cnn'):
    """
    Génère le rapport de classification complet
    """
    accuracy, predictions, labels = evaluate_model(model, test_loader, device, model_type)
    
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(labels, predictions, target_names=config.CLASSES))
    
    return predictions, labels

def plot_confusion_matrix(predictions, labels, model_name="Model"):
    """
    Affiche la matrice de confusion
    """
    cm = confusion_matrix(labels, predictions)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=config.CLASSES, 
                yticklabels=config.CLASSES)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45)
    plt.yticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{model_name.lower()}.png', dpi=150)
    plt.show()

def compare_models(results):
    """
    Compare les performances des trois modèles
    """
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    
    # Bar chart comparatif
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    plt.title('Comparaison des Modèles sur Fashion-MNIST', fontsize=14)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.xlabel('Modèle', fontsize=12)
    
    # Ajouter les valeurs sur les barres
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{acc:.2f}%', ha='center', va='bottom', fontsize=12)
    
    plt.ylim(0, 100)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150)
    plt.show()
    
    # Afficher le meilleur modèle
    best_model = model_names[np.argmax(accuracies)]
    print(f"\n🏆 Meilleur modèle: {best_model} avec {max(accuracies):.2f}% d'accuracy")
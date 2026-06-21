"""
Fonctions de visualisation
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import config

def show_sample_images(dataset, num_images=16):
    """
    Affiche un échantillon d'images du dataset
    """
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    axes = axes.ravel()
    
    for i in range(num_images):
        image, label = dataset[i]
        if isinstance(image, torch.Tensor):
            image = image.squeeze().numpy()
        
        axes[i].imshow(image, cmap='gray')
        axes[i].set_title(config.CLASSES[label])
        axes[i].axis('off')
    
    plt.suptitle('Fashion-MNIST Sample Images', fontsize=14)
    plt.tight_layout()
    plt.savefig('sample_images.png', dpi=150)
    plt.show()

def plot_training_history(history, model_name="Model"):
    """
    Visualise les courbes d'apprentissage
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    ax1.plot(history['train_loss'], label='Train Loss', marker='o')
    ax1.plot(history['val_loss'], label='Validation Loss', marker='s')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'{model_name} - Loss Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy curves
    ax2.plot(history['train_acc'], label='Train Accuracy', marker='o')
    ax2.plot(history['val_acc'], label='Validation Accuracy', marker='s')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title(f'{model_name} - Accuracy Curves')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'training_history_{model_name.lower()}.png', dpi=150)
    plt.show()

def display_predictions(model, test_loader, device, model_type='cnn', num_images=12):
    """
    Affiche les prédictions du modèle sur des images du test
    """
    model.eval()
    model = model.to(device)
    
    # Récupérer quelques images
    images, labels = next(iter(test_loader))
    images_subset = images[:num_images]
    labels_subset = labels[:num_images]
    
    # Prédictions
    with torch.no_grad():
        images_for_model = images_subset.to(device)
        
        if model_type == 'mlp':
            images_for_model = images_for_model.view(images_for_model.size(0), -1)
        elif model_type == 'rnn':
            images_for_model = images_for_model.squeeze(1)
        
        outputs = model(images_for_model)
        _, predictions = outputs.max(1)
    
    # Affichage
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    axes = axes.ravel()
    
    for i in range(num_images):
        img = images_subset[i].squeeze().numpy()
        true_label = config.CLASSES[labels_subset[i]]
        pred_label = config.CLASSES[predictions[i]]
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f'True: {true_label}\nPred: {pred_label}')
        axes[i].axis('off')
        
        # Colorer en vert si correct, rouge si faux
        if true_label == pred_label:
            axes[i].title.set_color('green')
        else:
            axes[i].title.set_color('red')
    
    plt.suptitle(f'Model Predictions - {model_type.upper()}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'predictions_{model_type}.png', dpi=150)
    plt.show()
# Notes Synthétiques : Classification Fashion-MNIST
## MLP, CNN et RNN

---

## 1. MLP (Multi-Layer Perceptron)

### Concept Général
Le MLP est un réseau de neurones entièrement connecté, composé de couches denses où chaque neurone est connecté à tous les neurones de la couche précédente.

### Architecture pour Fashion-MNIST
```
Input (28×28 = 784 neurons)
    ↓
Dense Layer 1 (256 neurons) + ReLU
    ↓
Dropout (0.2)
    ↓
Dense Layer 2 (128 neurons) + ReLU
    ↓
Dropout (0.2)
    ↓
Dense Layer 3 (64 neurons) + ReLU
    ↓
Output Layer (10 neurons) + Softmax
```

### Caractéristiques
- **Entrée** : Image aplatie (28×28 = 784 pixels)
- **Couches cachées** : Généralement 2-3 couches avec 128-256 neurones
- **Fonction d'activation** : ReLU (couches cachées), Softmax (sortie)
- **Nombre de paramètres** : ≈ 150,000-200,000

### Avantages
✓ Simple et rapide à entraîner
✓ Idéal pour comprendre les bases du deep learning
✓ Faible consommation en mémoire
✓ Tempo d'inférence très rapide

### Inconvénients
✗ N'exploite pas la structure spatiale des images
✗ Perd les connexions locales entre pixels
✗ Performance limitée (~95-97% de précision)
✗ Sensible au "curse of dimensionality"

### Hyperparamètres Recommandés
- Learning rate : 0.001-0.01
- Batch size : 64-128
- Epochs : 20-30
- Dropout rate : 0.2-0.5
- Optimizer : Adam ou SGD with momentum

### Cas d'Usage
- Classification tabéraire
- Données aplaties/vectorisées
- Prototype rapide
- Baseline pour comparaison

---

## 2. CNN (Convolutional Neural Network)

### Concept Général
Le CNN utilise des opérations de convolution pour extraire des caractéristiques locales et hiérarchiques des images. Il préserve la structure spatiale 2D des images.

### Architecture pour Fashion-MNIST
```
Input (1, 28, 28)
    ↓
Conv2D (32 filters, 3×3) + ReLU + MaxPool(2×2)
    ↓
Conv2D (64 filters, 3×3) + ReLU + MaxPool(2×2)
    ↓
Conv2D (128 filters, 3×3) + ReLU + MaxPool(2×2)
    ↓
Flatten
    ↓
Dense (256) + ReLU + Dropout(0.5)
    ↓
Dense (128) + ReLU + Dropout(0.5)
    ↓
Output (10) + Softmax
```

### Composants Clés

#### 1. Convolution
- Applique des filtres (kernels) 3×3 ou 5×5
- Extrait des features locales (edges, textures, patterns)
- Réduit le nombre de paramètres vs MLP

#### 2. ReLU (Rectified Linear Unit)
- f(x) = max(0, x)
- Introduit la non-linéarité

#### 3. Pooling (MaxPool)
- Réduit les dimensions spatiales
- Prend la valeur max dans une fenêtre 2×2
- Crée l'invariance à petites translations

#### 4. Flattening
- Convertit la sortie 3D en vecteur 1D

### Caractéristiques
- **Nombre de paramètres** : ≈ 100,000-150,000
- **Efficacité spatiale** : Supérieure au MLP
- **Feature learning** : Apprentissage hiérarchique des features

### Avantages
✓ Exploite la structure spatiale 2D
✓ Moins de paramètres que MLP (partage de poids)
✓ Excellente performance (~98-99% de précision)
✓ Robuste aux translations, rotations légères
✓ Idéal pour images
✓ Transfer learning facile

### Inconvénients
✗ Plus complexe à entraîner
✗ Plus de paramètres d'hypertuning
✗ Consommation mémoire plus élevée
✗ Temps d'inférence légèrement plus long

### Hyperparamètres Recommandés
- Learning rate : 0.001-0.002
- Batch size : 64-128
- Epochs : 15-25
- Conv filters : [32, 64, 128]
- Kernel size : 3×3
- Dropout rate : 0.3-0.5
- Optimizer : Adam

### Architecture Alternative (Plus simple)
```
Conv2D(16, 3×3) → ReLU → MaxPool(2×2)
Conv2D(32, 3×3) → ReLU → MaxPool(2×2)
Flatten
Dense(128) → ReLU → Dropout(0.5)
Dense(10) → Softmax
```

### Cas d'Usage
- Classification d'images
- Détection d'objets
- Segmentation sémantique
- Image style transfer
- **Idéal pour Fashion-MNIST**

---

## 3. RNN (Recurrent Neural Network)

### Concept Général
Le RNN traite les séquences en passant les informations à travers le temps. Chaque output dépend des inputs précédents.

### Approches pour Fashion-MNIST

#### Approche 1 : Séquence Horizontale
Traiter l'image ligne par ligne (28 pas de temps, chaque pas = 28 pixels)
```
Input : Séquence de 28 lignes (28×28)
    ↓
LSTM/GRU (128 units)
    ↓
LSTM/GRU (64 units)
    ↓
Dense (10) + Softmax
```

#### Approche 2 : Séquence Verticale
Traiter l'image colonne par colonne (même principe)

#### Approche 3 : Fusion CNN + RNN
```
CNN (feature extraction)
    ↓
RNN (temporal modeling)
    ↓
Dense (classification)
```

### Variantes RNN

#### LSTM (Long Short-Term Memory)
- Résout le problème de vanishing gradient
- Cellules avec Memory, Input, Output gates
- Meilleure performance pour séquences longues

#### GRU (Gated Recurrent Unit)
- Version simplifée du LSTM
- 2 gates (Reset, Update)
- Plus rapide à entraîner

### Caractéristiques
- **Nombre de paramètres** : ≈ 80,000-150,000
- **Complexité temporelle** : O(T × H²) où T=timesteps, H=hidden units
- **Handling de dépendances** : Excellent pour contexte long-terme

### Avantages
✓ Capture les dépendances temporelles
✓ Flexible (peut traiter différentes longueurs)
✓ Performance décente (~96-97%)
✓ Utile pour données séquentielles

### Inconvénients
✗ Non-optimal pour images (perd structure 2D)
✗ Convergence plus lente
✗ Vanishing/Exploding gradient
✗ Moins performant que CNN pour images (~2-3% moins)
✗ Plus lent à entraîner et inférer
✗ Difficile à interpréter

### Hyperparamètres Recommandés
- Learning rate : 0.001
- Batch size : 32-64
- Epochs : 20-30
- RNN units : 64-128
- RNN type : LSTM (meilleur) ou GRU
- Dropout rate : 0.2-0.3
- Optimizer : Adam
- Clip gradient : 1.0 (important pour RNN)

### Performance Attendue
- **LSTM horizontal** : ~96-97%
- **GRU horizontal** : ~95-96%
- **CNN + LSTM** : ~98-99%

### Cas d'Usage
- Séquences temporelles
- Traduction machine
- Reconnaissance de parole
- Prédiction de séries temporelles
- **Moins idéal pour Fashion-MNIST**

---

## 4. Comparaison Résumée

| Aspect | MLP | CNN | RNN |
|--------|-----|-----|-----|
| **Précision (Fashion-MNIST)** | 95-97% | 98-99% | 96-97% |
| **Nombre de paramètres** | 200K+ | 100-150K | 80-150K |
| **Temps d'entraînement** | Rapide | Moyen | Lent |
| **Temps d'inférence** | Très rapide | Rapide | Lent |
| **Structure spatiale** | ✗ | ✓ | Partielle |
| **Complexité** | Simple | Moyen | Complexe |
| **Mémorisation séquentielle** | ✗ | ✗ | ✓ |
| **Recommandé pour Images** | Non | **OUI** | Non |
| **Facilité d'implémentation** | Très facile | Facile | Moyen |

---

## 5. Recommandations Pratiques

### Pour votre projet Fashion-MNIST :

1. **Meilleur choix** : CNN
   - Spécialisé pour images
   - Meilleures performances
   - Équilibre complexité/performance

2. **À titre éducatif** : MLP
   - Comprendre les fondamentaux
   - Baseline rapide
   - Montrer limitations

3. **Expérience** : RNN
   - Comprendre approche séquentielle
   - Intéressant académiquement
   - Moins pratique ici

### Stratégie d'implémentation

```
Phase 1 : MLP (baseline)
  - Rapide à implémenter
  - Établir métrique de référence
  
Phase 2 : CNN (production)
  - Implémenter architecture optimisée
  - Ajuster hyperparamètres
  - Atteindre ~99% de précision
  
Phase 3 : RNN (apprentissage)
  - Explorer approche séquentielle
  - Comparer résultats
  - Analyser avantages/inconvénients
```

### Techniques d'amélioration

**Pour tous les modèles :**
- Data augmentation (rotations, flips)
- Batch normalization
- Learning rate scheduling
- Early stopping
- L1/L2 regularization
- Dropout approprié

**Spécifique CNN :**
- Augmenter nombre de filtres
- Ajouter couches convolutives
- Transfer learning (ResNet, VGG)

**Spécifique RNN :**
- Bidirectional LSTM
- Attention mechanism
- Stacked LSTM layers

---

## 6. Code Template PyTorch

### MLP Minimal
```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)
```

### CNN Minimal
```python
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64*7*7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64*7*7)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)
```

### RNN Minimal (LSTM)
```python
class RNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(28, 128, batch_first=True)
        self.lstm2 = nn.LSTM(128, 64, batch_first=True)
        self.fc = nn.Linear(64, 10)
    
    def forward(self, x):
        x = x.view(-1, 28, 28)  # (batch, seq_len, features)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x[:, -1, :]  # dernière timestep
        return self.fc(x)
```

---

## 7. Ressources Additionnelles

- Fashion-MNIST : http://github.com/zalandoresearch/fashion-mnist
- PyTorch Tutorials : https://pytorch.org/tutorials/
- Visualisation CNN : https://github.com/yosinski/deep-visualization-toolbox
- LSTM Explained : https://colah.github.io/posts/2015-08-Understanding-LSTMs/

---

**Dernière mise à jour** : 2026-05-24
**Sujet** : Classification d'images Fashion-MNIST (10 classes)
**Dataset** : 60,000 images d'entraînement, 10,000 de test (28×28 pixels, niveau de gris)

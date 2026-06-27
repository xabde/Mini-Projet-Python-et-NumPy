import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate

# ==========================================================
# 1. Implémentation des fonctions d'activation et dérivées
# ==========================================================
def sigmoid(z):
    # Forme numériquement stable pour éviter les overflow
    return np.where(z >= 0, 
                    1 / (1 + np.exp(-z)), 
                    np.exp(z) / (1 + np.exp(z)))

def sigmoid_derivative(out):
    return out * (1 - out)

def tanh_act(z):
    return np.tanh(z)

def tanh_derivative(out):
    return 1 - out**2

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

def leaky_relu(z, alpha=0.1):
    return np.where(z > 0, z, alpha * z)

def leaky_relu_derivative(z, alpha=0.1):
    return np.where(z > 0, 1.0, alpha)

# ==========================================================
# 2. Visualisation des fonctions d'activation
# ==========================================================
def plot_activations():
    x = np.linspace(-5, 5, 200)
    funcs = {
        'Sigmoid': sigmoid(x),
        'Tanh': tanh_act(x),
        'ReLU': relu(x),
        'Leaky ReLU': leaky_relu(x)
    }
    
    # Tracé comparatif sur une même figure
    plt.figure(figsize=(10, 5))
    for name, y in funcs.items():
        plt.plot(x, y, label=name, linewidth=2)
    plt.title("Comparaison des fonctions d'activation", fontsize=14)
    plt.xlabel("z", fontsize=12)
    plt.ylabel("f(z)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.show()
    
    # Grille de sous-figures 2x2
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    for i, (name, y) in enumerate(funcs.items()):
        axes[i].plot(x, y, color=colors[i], linewidth=2)
        axes[i].set_title(name, fontsize=12)
        axes[i].grid(True, linestyle='--', alpha=0.7)
        axes[i].set_xlabel("z")
        axes[i].set_ylabel("f(z)")
    plt.tight_layout()
    plt.show()

# ==========================================================
# 3, 4, 5. Réseau de neurones (Forward & Backward)
# ==========================================================
def initialize_parameters(input_dim, hidden_dim, output_dim, seed=42):
    np.random.seed(seed)
    # Initialisation de Xavier/He simplifiée
    W1 = np.random.randn(input_dim, hidden_dim) * 0.5
    b1 = np.zeros((1, hidden_dim))
    W2 = np.random.randn(hidden_dim, output_dim) * 0.5
    b2 = np.zeros((1, output_dim))
    return W1, b1, W2, b2

def forward(X, W1, b1, W2, b2, hidden_act='tanh'):
    # Couche cachée
    Z1 = X @ W1 + b1
    if hidden_act == 'tanh': A1 = tanh_act(Z1)
    elif hidden_act == 'relu': A1 = relu(Z1)
    elif hidden_act == 'leaky_relu': A1 = leaky_relu(Z1)
    
    # Couche de sortie
    Z2 = A1 @ W2 + b2
    A2 = sigmoid(Z2)
    
    cache = (X, Z1, A1, Z2, A2)
    return A2, cache

def mse_loss(y_hat, y):
    return np.mean((y_hat - y)**2)

def backward(cache, W2, y, hidden_act='tanh'):
    X, Z1, A1, Z2, A2 = cache
    m = X.shape[0]
    
    # Gradient de la Loss (MSE) par rapport à la sortie
    dA2 = 2 * (A2 - y) / m
    
    # Backprop à travers la couche de sortie (Sigmoid)
    dZ2 = dA2 * sigmoid_derivative(A2)
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    
    # Backprop à travers la couche cachée
    dA1 = dZ2 @ W2.T
    if hidden_act == 'tanh': dZ1 = dA1 * tanh_derivative(A1)
    elif hidden_act == 'relu': dZ1 = dA1 * relu_derivative(Z1)
    elif hidden_act == 'leaky_relu': dZ1 = dA1 * leaky_relu_derivative(Z1)
        
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    
    return dW1, db1, dW2, db2

# ==========================================================
# 6. Boucle d'entraînement
# ==========================================================
def train(X, y, input_dim, hidden_dim, output_dim, lr=0.8, epochs=2000, hidden_act='tanh', seed=42):
    W1, b1, W2, b2 = initialize_parameters(input_dim, hidden_dim, output_dim, seed)
    losses = []
    
    for epoch in range(epochs):
        y_hat, cache = forward(X, W1, b1, W2, b2, hidden_act)
        loss = mse_loss(y_hat, y)
        losses.append(loss)
        
        dW1, db1, dW2, db2 = backward(cache, W2, y, hidden_act)
        
        # Mise à jour des paramètres (Gradient Descent)
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
        
    return W1, b1, W2, b2, losses

# ==========================================================
# 7. Étude de l'influence des hyperparamètres
# ==========================================================
def study_hyperparameters(X, y):
    print("--- Étude de l'influence des hyperparamètres ---")
    
    # 7.1 Influence du taux d'apprentissage (Learning Rate)
    lrs = [0.1, 0.8, 2.0]
    plt.figure(figsize=(15, 4))
    for i, lr in enumerate(lrs):
        _, _, _, _, losses = train(X, y, 2, 3, 1, lr=lr, epochs=1000, hidden_act='tanh')
        plt.subplot(1, 3, i+1)
        plt.plot(losses, color='tab:blue')
        plt.title(f"Learning Rate = {lr}")
        plt.xlabel("Epochs"); plt.ylabel("Loss (MSE)")
        plt.grid(True, alpha=0.5)
    plt.tight_layout()
    plt.show()

    # 7.2 Influence du nombre de neurones cachés
    hidden_dims = [1, 3, 5]
    plt.figure(figsize=(15, 4))
    for i, h_dim in enumerate(hidden_dims):
        _, _, _, _, losses = train(X, y, 2, h_dim, 1, lr=0.8, epochs=1000, hidden_act='tanh')
        plt.subplot(1, 3, i+1)
        plt.plot(losses, color='tab:orange')
        plt.title(f"Hidden Dim = {h_dim}")
        plt.xlabel("Epochs"); plt.ylabel("Loss (MSE)")
        plt.grid(True, alpha=0.5)
    plt.tight_layout()
    plt.show()

    # 7.3 Influence de la fonction d'activation
    acts = ['tanh', 'relu', 'leaky_relu']
    plt.figure(figsize=(15, 4))
    for i, act in enumerate(acts):
        _, _, _, _, losses = train(X, y, 2, 3, 1, lr=0.8, epochs=1000, hidden_act=act)
        plt.subplot(1, 3, i+1)
        plt.plot(losses, color='tab:green')
        plt.title(f"Activation = {act}")
        plt.xlabel("Epochs"); plt.ylabel("Loss (MSE)")
        plt.grid(True, alpha=0.5)
    plt.tight_layout()
    plt.show()

# ==========================================================
# 8. Évaluation (Accuracy, Matrice de confusion, ROC)
# ==========================================================
def make_noisy_xor(n=100, noise=0.1, flip=0.05, seed=42):
    """Génère un dataset XOR bruité pour l'évaluation (Partie B du TP)"""
    rng = np.random.default_rng(seed)
    coins = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    labels = np.array([[0], [1], [1], [0]])
    X_noisy = np.repeat(coins, n, axis=0)
    y_noisy = np.repeat(labels, n, axis=0)
    X_noisy = X_noisy + rng.normal(0, noise, X_noisy.shape)
    mask = rng.random(len(y_noisy)) < flip
    y_noisy[mask] = 1 - y_noisy[mask]
    return X_noisy, y_noisy

def evaluate_model(X_train, y_train, X_test, y_test, hidden_dim=4, hidden_act='tanh', lr=0.5, epochs=2000):
    print("--- Entraînement et Évaluation du modèle ---")
    W1, b1, W2, b2, losses = train(X_train, y_train, 2, hidden_dim, 1, lr=lr, epochs=epochs, hidden_act=hidden_act)
    
    # Courbe de convergence
    plt.figure(figsize=(8, 4))
    plt.plot(losses, color='tab:red')
    plt.title("Convergence de la Loss (MSE)")
    plt.xlabel("Epochs"); plt.ylabel("Loss")
    plt.grid(True, alpha=0.5)
    plt.show()
    
    # Prédictions sur le set de test
    y_score, _ = forward(X_test, W1, b1, W2, b2, hidden_act)
    y_pred = (y_score >= 0.5).astype(int)
    
    # Accuracy
    accuracy = np.mean(y_pred == y_test)
    print(f"Accuracy: {accuracy:.4f}")
    
    # Matrice de confusion
    TP = np.sum((y_test == 1) & (y_pred == 1))
    TN = np.sum((y_test == 0) & (y_pred == 0))
    FP = np.sum((y_test == 0) & (y_pred == 1))
    FN = np.sum((y_test == 1) & (y_pred == 0))
    cm = np.array([[TN, FP], [FN, TP]])
    
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap='Blues', alpha=0.8)
    plt.title("Matrice de confusion")
    plt.colorbar()
    plt.xticks([0, 1], ["Prédit 0", "Prédit 1"])
    plt.yticks([0, 1], ["Réel 0", "Réel 1"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight='bold')
    plt.xlabel("Classe prédite"); plt.ylabel("Classe réelle")
    plt.show()
    
    # Courbe ROC et Calcul de l'AUC
    thresholds = np.linspace(1, 0, 200)
    TPR_list, FPR_list = [], []
    
    for t in thresholds:
        y_pred_t = (y_score >= t).astype(int)
        tp = np.sum((y_test == 1) & (y_pred_t == 1))
        tn = np.sum((y_test == 0) & (y_pred_t == 0))
        fp = np.sum((y_test == 0) & (y_pred_t == 1))
        fn = np.sum((y_test == 1) & (y_pred_t == 0))
        
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        TPR_list.append(tpr); FPR_list.append(fpr)
        
    TPR_arr = np.array(TPR_list)
    FPR_arr = np.array(FPR_list)
    auc = integrate.trapezoid(TPR_arr, FPR_arr)
    print(f"AUC (Area Under Curve): {auc:.4f}")
    
    plt.figure(figsize=(6, 5))
    plt.plot(FPR_arr, TPR_arr, label=f'ROC (AUC = {auc:.2f})', color='tab:purple', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.5)')
    plt.title("Courbe ROC")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.legend()
    plt.grid(True, alpha=0.5)
    plt.show()

# ==========================================================
# Exécution Principale
# ==========================================================
if __name__ == "__main__":
    # 1 & 2. Visualisation des fonctions d'activation
    plot_activations()
    
    # Dataset XOR de base (pour l'étude des hyperparamètres)
    X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_xor = np.array([[0], [1], [1], [0]])
    
    # 7. Étude de l'influence des hyperparamètres
    study_hyperparameters(X_xor, y_xor)
    
    # 8. Évaluation sur un dataset bruité (pour des métriques réalistes)
    X_all, y_all = make_noisy_xor(n=100, noise=0.15, flip=0.05, seed=42)
    
    # Séparation Train / Test (80% / 20%)
    indices = np.arange(len(X_all))
    np.random.shuffle(indices)
    cut = int(0.8 * len(X_all))
    X_train, X_test = X_all[indices[:cut]], X_all[indices[cut:]]
    y_train, y_test = y_all[indices[:cut]], y_all[indices[cut:]]
    
    evaluate_model(X_train, y_train, X_test, y_test, hidden_dim=4, hidden_act='tanh', lr=0.5, epochs=3000)
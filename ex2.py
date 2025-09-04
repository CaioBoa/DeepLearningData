import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Reprodutibilidade
np.random.seed(42)

# -----------------------------
# 1) Define parâmetros 5D
# -----------------------------
# Classe A
mu_A = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
Sigma_A = np.array([
    [1.0, 0.8, 0.1, 0.0, 0.0],
    [0.8, 1.0, 0.3, 0.0, 0.0],
    [0.1, 0.3, 1.0, 0.5, 0.0],
    [0.0, 0.3, 0.5, 1.0, 0.2],
    [0.0, 0.0, 0.0, 0.2, 1.0],
], dtype=float)

# Classe B
mu_B = np.array([1.5, 1.5, 1.5, 1.5, 1.5])
Sigma_B = np.array([
    [ 1.5, -0.7,  0.2,  0.0, 0.0],
    [-0.7,  1.5,  0.4,  0.0, 0.0],
    [ 0.2,  0.4,  1.5,  0.6, 0.0],
    [ 0.0,  0.0,  0.6,  1.5, 0.3],
    [ 0.0,  0.0,  0.0,  0.3, 1.5],
], dtype=float)

# -----------------------------
# 2) Geração dos dados (5D)
# -----------------------------
nA, nB = 500, 500
XA = np.random.multivariate_normal(mean=mu_A, cov=Sigma_A, size=nA)
XB = np.random.multivariate_normal(mean=mu_B, cov=Sigma_B, size=nB)

# Empilha dados e rótulos
X_5d = np.vstack([XA, XB])         # (1000, 5)
y    = np.array([0]*nA + [1]*nB)  # 0 = Classe A, 1 = Classe B

# -----------------------------
# 3) Redução de dimensionalidade (PCA → 2D)
# -----------------------------
pca = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(X_5d)     # (1000, 2)

# -----------------------------
# 4) Visualização (apenas pontos)
# -----------------------------
plt.figure(figsize=(8, 6))
plt.scatter(X_2d[y==0, 0], X_2d[y==0, 1], alpha=0.6, s=18, label="Class A")
plt.scatter(X_2d[y==1, 0], X_2d[y==1, 1], alpha=0.6, s=18, label="Class B")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Exercise 2 — PCA (5D → 2D) scatter")
plt.legend()
plt.tight_layout()
plt.show()

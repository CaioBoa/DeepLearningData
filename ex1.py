import numpy as np
import matplotlib.pyplot as plt

# Garante reprodutibilidade dos números aleatórios
np.random.seed(42)

def draw_line(ax, point1, point2, style='--', color='k', lw=2):
    """
    Desenha uma linha entre dois pontos no gráfico.

    Parâmetros:
    - ax: objeto matplotlib.axes onde a linha será desenhada.
    - point1: tupla (x1, y1) do primeiro ponto.
    - point2: tupla (x2, y2) do segundo ponto.
    - style: estilo da linha (default='--' tracejada).
    - color: cor da linha (default='k' preto).
    - lw: espessura da linha.
    - label: legenda opcional para a linha.
    """
    x_vals = [point1[0], point2[0]]
    y_vals = [point1[1], point2[1]]
    ax.plot(x_vals, y_vals, style, color=color, lw=lw)

# Parâmetros das distribuições gaussianas:
# means = lista de tuplas (μx, μy) = médias em cada eixo
# stds = lista de tuplas (σx, σy) = desvios em cada eixo
means = [(2,3), (5,6), (8,1), (15,4)]
stds = [(0.8,2.5), (1.2,1.9), (0.9,0.9), (0.5,2.0)]

# Listas para acumular pontos (X) e rótulos (y)
X = []
y = []

# Para cada classe (0,1,2,3) gera 100 pontos 2D
# np.random.normal aceita tuplas em loc/scale
# - loc=(μx, μy) => média por eixo
# - scale=(σx, σy) => desvio por eixo
# Isso equivale a gaussianas 2D com covariância diagonal
for i, (mean, std) in enumerate(zip(means, stds)):
    points = np.random.normal(loc=mean, scale=std, size=(100,2))
    X.append(points)               # pontos da classe i
    y.append(np.full(100, i))      # vetor [i, i, ..., i] (100 vezes)

# Empilha todas as classes em um único array
X = np.vstack(X)  # shape (400, 2)
y = np.hstack(y)  # shape (400,)

# Cria o gráfico de dispersão
fig, ax = plt.subplots(figsize=(8,6))
for i in range(4):
    # Plota os pontos da classe i
    ax.scatter(X[y==i,0], X[y==i,1], label=f'Class {i}', alpha=0.7)

#Desenhando linhas arbitrarias de separação
draw_line(ax, (5,-3), (2,15), style='-', color='purple')
draw_line(ax, (4.5,1.5), (12.5,5), style='-', color='purple')
draw_line(ax, (12.5,-3), (12.5,15), style='-', color='purple')

ax.legend()
ax.set_title("Synthetic 2D Gaussian Dataset")
ax.set_xlabel("X1")
ax.set_ylabel("X2")
plt.show()


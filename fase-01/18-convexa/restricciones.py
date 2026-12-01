import numpy as np

# =============================================
# 1. OPTIMIZAR CON UNA REGLA (Lagrange)
# =============================================
# Busco el punto más cercano al origen (minimizar x² + y²)
# pero CON LA REGLA de estar sobre la recta x + y = 4.
#
# Lagrange: en el óptimo, las dos "pendientes" apuntan igual:
#   2x = lambda ,  2y = lambda ,  x + y = 4   -> ¡un sistema lineal como en la 1.17!
A = np.array([[2.0, 0.0, -1.0],
              [0.0, 2.0, -1.0],
              [1.0, 1.0,  0.0]])
b = np.array([0.0, 0.0, 4.0])
x, y, lam = np.linalg.solve(A, b)
print("=== EL PUNTO DE LA RECTA x + y = 4 MÁS CERCA DEL ORIGEN ===")
print(f"Lagrange:  x = {x:.2f}, y = {y:.2f}  (lambda = {lam:.2f})  distancia² = {x**2 + y**2:.2f}")

# Comprobación a lo bruto: probar 10.001 puntos de la recta
xs = np.linspace(-10, 14, 10_001)
ys = 4 - xs
mejor = np.argmin(xs**2 + ys**2)
print(f"A lo bruto: x = {xs[mejor]:.2f}, y = {ys[mejor]:.2f}  distancia² = {xs[mejor]**2 + ys[mejor]**2:.2f}")

# =============================================
# 2. L1 vs L2: ¿qué regularización deja pesos EXACTAMENTE a cero?
# =============================================
rng = np.random.default_rng(0)
n, d = 100, 10
X = rng.normal(0, 1, (n, d))
w_real = np.array([3.0, -2.0, 1.5, 0, 0, 0, 0, 0, 0, 0])   # solo 3 columnas importan
y_obs = X @ w_real + rng.normal(0, 0.5, n)

# L2 (ridge): fórmula directa de la 1.17
lam = 20.0
w_l2 = np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y_obs)

# L1 (lasso): descenso del gradiente + "recorte" hacia el 0
def recortar(w, umbral):
    return np.sign(w) * np.maximum(np.abs(w) - umbral, 0)

w_l1 = np.zeros(d)
paso = 1 / np.linalg.norm(X, 2) ** 2
for _ in range(5000):
    grad = X.T @ (X @ w_l1 - y_obs)
    w_l1 = recortar(w_l1 - paso * grad, paso * lam)

np.set_printoptions(precision=3, suppress=True)
w_l1 = w_l1 + 0.0   # quita los "-0" (cero con signo)
print("\n=== 10 COLUMNAS, SOLO LAS 3 PRIMERAS IMPORTAN ===")
print(f"Pesos reales: {w_real}")
print(f"Con L2:       {w_l2}")
print(f"Con L1:       {w_l1}")
print(f"\nPesos exactamente a cero -> L2: {np.sum(w_l2 == 0)} de 10 | L1: {np.sum(w_l1 == 0)} de 10")
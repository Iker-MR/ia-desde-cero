import numpy as np
import warnings
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
rng = np.random.default_rng(1)

# Los mismos datos de la lección 2.01: una ola con ruido, solo 15 puntos para aprender
def realidad(x):
    return np.sin(2 * np.pi * x)

def datos(n):
    x = rng.uniform(0, 1, n)
    return x.reshape(-1, 1), realidad(x) + rng.normal(0, 0.2, n)

X_train, y_train = datos(15)
X_val, y_val = datos(50)

# =============================================
# 1. REGRESIÓN POLINÓMICA = regresión LINEAL con columnas nuevas: x, x², x³...
# =============================================
print("=== DE UNA COLUMNA (x) A MUCHAS (x, x², x³, ...) ===")
print(PolynomialFeatures(3, include_bias=False).fit_transform([[2.0]]), "<- x = 2 con grado 3")

# =============================================
# 2. GRADO 14 SIN FRENO vs CON RIDGE (pesos castigados si son grandes)
# =============================================
print("\n=== GRADO 14 CON DISTINTA FUERZA DE RIDGE (alpha) ===")
print(" alpha  | MSE validación | tamaño de los pesos")
for alpha in [0, 0.0001, 0.01, 1, 1000]:
    regresion = LinearRegression() if alpha == 0 else Ridge(alpha=alpha)
    modelo = make_pipeline(PolynomialFeatures(14, include_bias=False), StandardScaler(), regresion)
    modelo.fit(X_train, y_train)                       # las 3 piezas aprenden en orden
    mse_val = mean_squared_error(y_val, modelo.predict(X_val))
    pesos = modelo[-1].coef_
    tam = f"{np.abs(pesos).sum():,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")
    print(f"{alpha:>7} | {mse_val:>14.4f} | {tam:>14}")

# =============================================
# 3. LO DEL BLOQUE 2 EN 3 LÍNEAS CON SCIKIT-LEARN
# =============================================
rng2 = np.random.default_rng(7)
n = 200
X = np.column_stack([rng2.uniform(40, 150, n), rng2.integers(1, 6, n),
                     rng2.uniform(0, 60, n), rng2.uniform(0, 20, n)]).astype(float)
precio = 50 + X @ np.array([2.0, 10, -0.8, -4]) + rng2.normal(0, 15, n)

modelo = make_pipeline(StandardScaler(), LinearRegression())
modelo.fit(X[:160], precio[:160])
print("\n=== LOS PISOS DEL BLOQUE 2 CON SCIKIT-LEARN ===")
print(f"R² en el test: {modelo.score(X[160:], precio[160:]):.3f}")
import numpy as np

rng = np.random.default_rng(7)
np.seterr(all="ignore")

# =============================================
# 1. LOS DATOS: 200 pisos con 4 columnas
# =============================================
n = 200
metros = rng.uniform(40, 150, n)
habitaciones = rng.integers(1, 6, n).astype(float)
antiguedad = rng.uniform(0, 60, n)
distancia = rng.uniform(0, 20, n)                 # km al centro
precio = (50 + 2.0 * metros + 10 * habitaciones - 0.8 * antiguedad - 4 * distancia
          + rng.normal(0, 15, n))                 # miles de €

nombres = ["metros", "habitaciones", "antigüedad", "distancia"]
X = np.column_stack([metros, habitaciones, antiguedad, distancia])
X_train, X_test = X[:160], X[160:]
y_train, y_test = precio[:160], precio[160:]

print("=== CADA COLUMNA VIVE EN UNA ESCALA DISTINTA ===")
for i, nom in enumerate(nombres):
    print(f"{nom:>13}: de {X_train[:, i].min():6.1f} a {X_train[:, i].max():6.1f}")

# =============================================
# 2. MODELO: precio = w1·metros + w2·habit. + w3·antig. + w4·dist. + b
# =============================================
def entrenar(X, y, tasa, pasos):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(pasos):
        error = X @ w + b - y
        w -= tasa * 2 * X.T @ error / len(y)
        b -= tasa * 2 * error.mean()
    return w, b

def mse(X, y, w, b):
    return np.mean((X @ w + b - y) ** 2)

# Sin escalar: con una tasa de 0,0001 ya explota (por culpa de los metros), así que...
w, b = entrenar(X_train, y_train, tasa=0.00005, pasos=2000)
print(f"\n=== SIN ESCALAR (tasa 0,00005, 2000 pasos) ===")
print(f"MSE: {mse(X_train, y_train, w, b):.1f} | b (precio base) = {b:.2f}")

# =============================================
# 3. ESCALAR: restar la media y dividir entre la desviación típica (lección 1.15)
#    (¡con la media y desviación del TRAIN!)
# =============================================
media, desv = X_train.mean(axis=0), X_train.std(axis=0)
Xs_train = (X_train - media) / desv
Xs_test = (X_test - media) / desv

w_s, b_s = entrenar(Xs_train, y_train, tasa=0.1, pasos=200)
print(f"\n=== ESCALADO (tasa 0,1, solo 200 pasos) ===")
print(f"MSE: {mse(Xs_train, y_train, w_s, b_s):.1f}")

A = np.column_stack([Xs_train, np.ones(160)])
exacto = np.linalg.solve(A.T @ A, A.T @ y_train)
print(f"MSE de la fórmula directa: {mse(Xs_train, y_train, exacto[:4], exacto[4]):.1f}")

print("\n¿Qué columna pesa más? (pesos con todo en la misma escala)")
for nom, peso in sorted(zip(nombres, w_s), key=lambda t: -abs(t[1])):
    print(f"{nom:>13}: {peso:+7.1f}")

# =============================================
# 4. R²: ¿cuánto mejor que predecir siempre la media? (en el TEST)
# =============================================
pred = Xs_test @ w_s + b_s
error_modelo = np.sum((y_test - pred) ** 2)
error_media = np.sum((y_test - y_test.mean()) ** 2)
r2 = 1 - error_modelo / error_media
print(f"\n=== R² EN EL TEST ===")
print(f"Error del modelo: {error_modelo:,.0f} | error de predecir la media: {error_media:,.0f}".replace(",", "."))
print(f"R² = 1 - {error_modelo:,.0f} / {error_media:,.0f} = {r2:.3f}".replace(",", "."))
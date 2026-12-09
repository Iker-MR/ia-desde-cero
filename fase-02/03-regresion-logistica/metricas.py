import numpy as np

rng = np.random.default_rng(11)

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

# =============================================
# 1. LOS DATOS: 2.000 pacientes, solo el 5 % tiene una enfermedad rara
#    2 columnas: dos valores de una analítica
# =============================================
n = 2000
enfermo = (rng.uniform(0, 1, n) < 0.05).astype(int)
X = rng.normal(0, 1, (n, 2)) + enfermo[:, None] * np.array([1.8, 1.2])

X_train, y_train = X[:1400], enfermo[:1400]
X_test, y_test = X[1400:], enfermo[1400:]
print(f"Pacientes del test: {len(y_test)} | enfermos: {y_test.sum()} ({y_test.mean():.0%})")

# =============================================
# 2. MATRIZ DE CONFUSIÓN Y MÉTRICAS
# =============================================
def evaluar(pred, real, titulo):
    VP = np.sum((pred == 1) & (real == 1))   # enfermo y lo detecta        ✓
    FN = np.sum((pred == 0) & (real == 1))   # enfermo y NO lo detecta     ✗ (el peligroso)
    FP = np.sum((pred == 1) & (real == 0))   # sano pero da la alarma      ✗
    VN = np.sum((pred == 0) & (real == 0))   # sano y dice sano            ✓
    exactitud = (VP + VN) / len(real)
    precision = VP / (VP + FP) if VP + FP > 0 else 0.0
    exhaustividad = VP / (VP + FN)
    f1 = 2 * precision * exhaustividad / (precision + exhaustividad) if precision + exhaustividad > 0 else 0.0
    print(f"\n=== {titulo} ===")
    print(f"                 dice ENFERMO | dice SANO")
    print(f"  está enfermo:  {VP:>12} | {FN:>9}")
    print(f"  está sano:     {FP:>12} | {VN:>9}")
    print(f"  Exactitud: {exactitud:.0%} | Precisión: {precision:.0%} | "
          f"Exhaustividad: {exhaustividad:.0%} | F1: {f1:.2f}")

# El modelo "tonto": decir siempre SANO
evaluar(np.zeros(len(y_test), dtype=int), y_test, "MODELO TONTO: SIEMPRE 'SANO'")

# =============================================
# 3. REGRESIÓN LOGÍSTICA (la del bloque 1, ahora con 2 columnas)
# =============================================
w, b = np.zeros(2), 0.0
for _ in range(3000):
    p = sigmoide(X_train @ w + b)
    error = p - y_train
    w -= 0.5 * X_train.T @ error / len(y_train)
    b -= 0.5 * error.mean()

prob_test = sigmoide(X_test @ w + b)
evaluar((prob_test >= 0.5).astype(int), y_test, "REGRESIÓN LOGÍSTICA, UMBRAL 50 %")

# =============================================
# 4. MOVER EL UMBRAL
# =============================================
for umbral in [0.3, 0.1]:
    evaluar((prob_test >= umbral).astype(int), y_test, f"REGRESIÓN LOGÍSTICA, UMBRAL {umbral * 100:.0f} %")
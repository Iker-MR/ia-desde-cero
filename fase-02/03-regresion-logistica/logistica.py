import numpy as np

rng = np.random.default_rng(3)

def sigmoide(z):
    """Aplasta cualquier número en una probabilidad entre 0 y 1."""
    return 1 / (1 + np.exp(-z))

# =============================================
# 1. LOS DATOS: 200 alumnos -> horas de estudio y si aprobaron (1) o no (0)
# =============================================
horas = rng.uniform(0, 10, 200)
aprueba = (rng.uniform(0, 1, 200) < sigmoide(1.5 * (horas - 4.5))).astype(float)

print("=== LA SIGMOIDE ===")
for z in [-10, -2, 0, 2, 10]:
    print(f"sigmoide({z:>3}) = {sigmoide(z):.4f}")

# =============================================
# 2. INTENTO 1: una regresión LINEAL con respuestas 0 y 1
# =============================================
A = np.column_stack([horas, np.ones(200)])
w_lin, b_lin = np.linalg.lstsq(A, aprueba, rcond=None)[0]
print("\n=== REGRESIÓN LINEAL (la de la 2.02) ===")
for h in [0, 5, 12]:
    print(f"{h:>2} horas -> 'probabilidad' {w_lin * h + b_lin:+.2f}")

# =============================================
# 3. REGRESIÓN LOGÍSTICA = recta + sigmoide, entrenada con descenso del gradiente
# =============================================
def entropia_cruzada(p, y):
    """La pérdida: castiga mucho estar MUY seguro y equivocarse (lección 1.09)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

w, b = 0.0, 0.0
print("\n=== ENTRENANDO LA REGRESIÓN LOGÍSTICA ===")
for paso in range(1, 3001):
    p = sigmoide(w * horas + b)
    error = p - aprueba                     # ¡la misma forma que en la regresión lineal!
    w -= 0.1 * np.mean(error * horas)
    b -= 0.1 * np.mean(error)
    if paso in (1, 100, 1000, 3000):
        print(f"paso {paso:>4}: w = {w:5.2f} | b = {b:6.2f} | pérdida = {entropia_cruzada(p, aprueba):.3f}")

print("\n=== PROBABILIDAD DE APROBAR ===")
for h in [0, 2, 4, 6, 8, 12]:
    print(f"{h:>2} horas -> {sigmoide(w * h + b):8.3%}")

frontera = -b / w                           # donde w·x + b = 0 -> sigmoide = 50 %
aciertos = np.mean((sigmoide(w * horas + b) >= 0.5) == aprueba)
print(f"\nFrontera de decisión (50 %): {frontera:.2f} horas")
print(f"Precisión: {aciertos:.0%}")
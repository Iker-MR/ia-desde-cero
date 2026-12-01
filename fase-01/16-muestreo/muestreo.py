import numpy as np

rng = np.random.default_rng(0)

# =============================================
# 1. MONTE CARLO: calcular pi tirando dardos
# =============================================
def estimar_pi(n):
    """Dardos al azar en un cuadrado de 1x1. Los que caen dentro del cuarto de círculo / total ≈ pi/4."""
    x = rng.uniform(0, 1, n)
    y = rng.uniform(0, 1, n)
    dentro = (x**2 + y**2) <= 1
    return 4 * dentro.mean()

print("=== CALCULAR PI A DARDAZOS ===")
for n in [100, 10_000, 1_000_000]:
    errores = [abs(estimar_pi(n) - np.pi) for _ in range(50)]   # repetimos 50 veces
    print(f"{n:>9} dardos: un intento da {estimar_pi(n):.5f} | error típico {np.mean(errores):.5f}")
print(f"Pi de verdad:     {np.pi:.5f}")

# =============================================
# 2. LA RULETA: elegir la siguiente palabra según su probabilidad
# =============================================
palabras = ["gato", "perro", "pez", "dragón"]
probs = np.array([0.50, 0.30, 0.15, 0.05])
acumulado = np.cumsum(probs)          # [0.50, 0.80, 0.95, 1.00]

def ruleta():
    u = rng.uniform(0, 1)             # número al azar entre 0 y 1
    return palabras[np.searchsorted(acumulado, u)]   # el primer tramo que lo contiene

print("\n=== LA RULETA DE PALABRAS ===")
print(f"Tramos: gato [0-0,50) | perro [0,50-0,80) | pez [0,80-0,95) | dragón [0,95-1]")
print(f"Ejemplo de 10 giros: {[ruleta() for _ in range(10)]}")
conteo = {p: 0 for p in palabras}
for _ in range(10_000):
    conteo[ruleta()] += 1
for p, pr in zip(palabras, probs):
    print(f"{p:>7}: {conteo[p]:>5} de 10.000 (esperado {pr * 10_000:.0f})")

# =============================================
# 3. MONTE CARLO PARA CUALQUIER PREGUNTA: el problema del cumpleaños
# =============================================
print("\n=== ¿DOS PERSONAS CUMPLEN AÑOS EL MISMO DÍA? (100.000 clases simuladas) ===")
for personas in [10, 23, 50]:
    clases = rng.integers(0, 365, (100_000, personas))
    repetido = np.array([len(set(c)) < personas for c in clases])
    print(f"Clase de {personas:>2}: {repetido.mean():.1%}")
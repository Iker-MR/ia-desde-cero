import numpy as np

rng = np.random.default_rng(4)

# =============================================
# 1. KNN A MANO: "dime con quién andas y te diré quién eres"
# =============================================
def knn_predecir(x, X, y, k):
    dist = np.sqrt(np.sum((X - x) ** 2, axis=1))     # distancia euclídea a TODOS
    vecinos = np.argsort(dist)[:k]                    # los k más cercanos
    return int(np.mean(y[vecinos]) > 0.5), vecinos, dist[vecinos]

def aro(n, ruido=0.10):
    ang = rng.uniform(0, 2 * np.pi, n // 2)
    dentro = rng.normal(0, 0.8, (n // 2, 2))
    fuera = np.column_stack([3 * np.cos(ang), 3 * np.sin(ang)]) + rng.normal(0, 0.6, (n // 2, 2))
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    r = rng.uniform(0, 1, n) < ruido
    y[r] = 1 - y[r]
    return np.vstack([dentro, fuera]), y

X_tr, y_tr = aro(300)
X_te, y_te = aro(1000)

punto = np.array([1.6, 1.0])
pred, vecinos, dist = knn_predecir(punto, X_tr, y_tr, k=5)
print("=== LOS 5 VECINOS DEL PUNTO (1.6, 1.0) ===")
for v, d in zip(vecinos, dist):
    print(f"vecino ({X_tr[v, 0]:5.2f}, {X_tr[v, 1]:5.2f}) a distancia {d:.2f} -> {'FUERA' if y_tr[v] else 'DENTRO'}")
print(f"Votación: {y_tr[vecinos].sum()} FUERA y {5 - y_tr[vecinos].sum()} DENTRO -> {'FUERA' if pred else 'DENTRO'}")

# =============================================
# 2. ¿CUÁNTOS VECINOS? El valor de K
# =============================================
def exactitud(Xa, ya, Xb, yb, k):
    return np.mean([knn_predecir(x, Xa, ya, k)[0] == t for x, t in zip(Xb, yb)])

print("\n=== EL ARO: train vs test según K ===")
for k in [1, 5, 15, 51, 151]:
    print(f"K = {k:>3}: train {exactitud(X_tr, y_tr, X_tr, y_tr, k):.0%} | test {exactitud(X_tr, y_tr, X_te, y_te, k):.0%}")

# =============================================
# 3. LA TRAMPA DE LAS UNIDADES: sueldo en euros, deuda en %
# =============================================
def prestamos(n):
    sueldo = rng.uniform(15000, 80000, n)         # euros: números ENORMES
    deuda = rng.uniform(0, 60, n)                 # porcentaje: números pequeños
    y = ((sueldo > 30000) & (deuda < 35)).astype(int)
    return np.column_stack([sueldo, deuda]), y

P_tr, q_tr = prestamos(400)
P_te, q_te = prestamos(1000)

# Dos clientes y un tercero a comparar
a, b, c = np.array([50000, 10]), np.array([50300, 55]), np.array([52000, 10])
print("\n=== ¿QUIÉN SE PARECE MÁS AL CLIENTE A (50.000 €, deuda 10 %)? ===")
print(f"B (50.300 €, deuda 55 %): distancia {np.linalg.norm(a - b):7.1f}")
print(f"C (52.000 €, deuda 10 %): distancia {np.linalg.norm(a - c):7.1f}")

print("\n=== KNN (K = 5) EN LOS PRÉSTAMOS ===")
print(f"sin escalar: test {exactitud(P_tr, q_tr, P_te, q_te, 5):.0%}")
media, desv = P_tr.mean(axis=0), P_tr.std(axis=0)
esc = lambda M: (M - media) / desv                # misma escala para las dos columnas
print(f"escalando:   test {exactitud(esc(P_tr), q_tr, esc(P_te), q_te, 5):.0%}")
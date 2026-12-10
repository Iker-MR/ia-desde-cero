import time
import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(6)

# =============================================
# 1. LA MALDICIÓN DE LA DIMENSIONALIDAD
#    1.000 puntos al azar: ¿el más cercano y el más lejano se parecen?
# =============================================
print("=== DISTANCIAS SEGÚN EL NÚMERO DE COLUMNAS ===")
for D in [2, 10, 100, 1000]:
    X = rng.uniform(0, 1, (1000, D))
    q = rng.uniform(0, 1, D)                      # un punto de consulta
    d = np.linalg.norm(X - q, axis=1)
    print(f"D = {D:>4}: más cercano {d.min():6.2f} | más lejano {d.max():6.2f} | cercano/lejano = {d.min() / d.max():.2f}")

# =============================================
# 2. COLUMNAS BASURA: préstamos (2 columnas útiles) + columnas de ruido
# =============================================
def prestamos(n, basura):
    sueldo = rng.uniform(15000, 80000, n)
    deuda = rng.uniform(0, 60, n)
    y = ((sueldo > 30000) & (deuda < 35)).astype(int)
    ruido = rng.uniform(0, 1, (n, basura))        # columnas que no tienen nada que ver
    return np.column_stack([sueldo, deuda, ruido]), y

print("\n=== KNN (K = 15, escalado) CON COLUMNAS BASURA ===")
for basura in [0, 2, 10, 50]:
    X_tr, y_tr = prestamos(400, basura)
    X_te, y_te = prestamos(1000, basura)
    esc = StandardScaler().fit(X_tr)
    knn = KNeighborsClassifier(n_neighbors=15).fit(esc.transform(X_tr), y_tr)
    print(f"{basura:>2} columnas basura: test {knn.score(esc.transform(X_te), y_te):.0%}")

# =============================================
# 3. KNN PARA NÚMEROS: el precio de un piso = media de sus vecinos
# =============================================
m2 = rng.uniform(40, 160, 300)
precio = 2500 * m2 + rng.normal(0, 30000, 300)    # unos 2.500 €/m² con ruido
reg = KNeighborsRegressor(n_neighbors=5).fit(m2.reshape(-1, 1), precio)
print("\n=== PRECIO DE UN PISO (media de los 5 vecinos) ===")
for metros in [60, 100, 140, 300]:
    print(f"{metros:>3} m²: {reg.predict([[metros]])[0]:>9,.0f} €".replace(",", "."))

# =============================================
# 4. VELOCIDAD: entrenar vs predecir, y fuerza bruta vs KD-tree
#    200.000 puntos en 2D, 2.000 consultas
# =============================================
X = rng.uniform(0, 100, (200_000, 2))
y = (X[:, 0] > X[:, 1]).astype(int)
Q = rng.uniform(0, 100, (2000, 2))
print("\n=== VELOCIDAD CON 200.000 PUNTOS ===")
for algoritmo in ["brute", "kd_tree"]:
    knn = KNeighborsClassifier(n_neighbors=5, algorithm=algoritmo)
    t0 = time.perf_counter(); knn.fit(X, y); t1 = time.perf_counter()
    knn.predict(Q); t2 = time.perf_counter()
    print(f"{algoritmo:>8}: entrenar {(t1 - t0) * 1000:7.1f} ms | predecir 2.000 puntos {(t2 - t1) * 1000:7.1f} ms")
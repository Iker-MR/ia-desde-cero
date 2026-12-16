import numpy as np
from sklearn.neighbors import KNeighborsClassifier

rng = np.random.default_rng(10)

# =============================================
# 1. LOS DATOS: 200 clientes, ¿devolverán el préstamo?
#    (el aro de siempre, con 10 % de etiquetas equivocadas)
# =============================================
def aro(n):
    ang = rng.uniform(0, 2 * np.pi, n // 2)
    dentro = rng.normal(0, 0.8, (n // 2, 2))
    fuera = np.column_stack([3 * np.cos(ang), 3 * np.sin(ang)]) + rng.normal(0, 0.6, (n // 2, 2))
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    r = rng.uniform(0, 1, n) < 0.10
    y[r] = 1 - y[r]
    return np.vstack([dentro, fuera]), y

X, y = aro(200)
X_mundo, y_mundo = aro(20000)          # "el mundo real": datos que nunca veremos al entrenar
knn = lambda: KNeighborsClassifier(n_neighbors=15)
print(f"Exactitud REAL del modelo (20.000 datos nuevos): {knn().fit(X, y).score(X_mundo, y_mundo):.0%}")

# =============================================
# 2. UN SOLO REPARTO TRAIN/TEST: ¿cuánto depende de la suerte?
# =============================================
print("\n=== 8 REPARTOS 80/20 DISTINTOS DEL MISMO MODELO ===")
notas = []
for i in range(8):
    idx = rng.permutation(len(X))
    tr, te = idx[:160], idx[160:]
    notas.append(knn().fit(X[tr], y[tr]).score(X[te], y[te]))
print("test:", " | ".join(f"{a:.0%}" for a in notas))
print(f"del {min(notas):.0%} al {max(notas):.0%} -> ¡el mismo modelo!")

# =============================================
# 3. VALIDACIÓN CRUZADA (K-FOLD) A MANO: 5 trozos, cada uno es test una vez
# =============================================
def validacion_cruzada(X, y, k=5):
    idx = rng.permutation(len(X))
    trozos = np.array_split(idx, k)
    notas = []
    for i in range(k):
        te = trozos[i]
        tr = np.concatenate([trozos[j] for j in range(k) if j != i])
        notas.append(knn().fit(X[tr], y[tr]).score(X[te], y[te]))
    return np.array(notas)

cv = validacion_cruzada(X, y)
print("\n=== VALIDACIÓN CRUZADA (5 trozos) ===")
print("cada trozo:", " | ".join(f"{a:.0%}" for a in cv))
print(f"media {cv.mean():.0%} ± {cv.std():.0%}")

# =============================================
# 4. LA TRAMPA: elegir el "mejor" mirando el test
#    100 modelos que responden AL AZAR, evaluados en un test de 40 clientes
# =============================================
y_test = rng.integers(0, 2, 40)
y_nuevos = rng.integers(0, 2, 10000)
mejor = max(range(100), key=lambda s: np.mean(np.random.default_rng(s).integers(0, 2, 40) == y_test))
nota_test = np.mean(np.random.default_rng(mejor).integers(0, 2, 40) == y_test)
print("\n=== 100 MODELOS QUE TIRAN UNA MONEDA ===")
print(f"el 'mejor' en el test: {nota_test:.0%}")
moneda = np.random.default_rng(mejor)
moneda.integers(0, 2, 40)                                  # (las 40 respuestas que ya dio en el test)
print(f"ese mismo modelo con datos nuevos: {np.mean(moneda.integers(0, 2, 10000) == y_nuevos):.0%}")

# =============================================
# 5. DATOS DESEQUILIBRADOS: 100 transacciones, solo 5 fraudes
# =============================================
fraude = np.array([1] * 5 + [0] * 95)
print("\n=== ¿CUÁNTOS FRAUDES CAEN EN CADA UNO DE LOS 5 TROZOS? ===")
for intento in range(3):
    trozos = np.array_split(rng.permutation(100), 5)
    print(f"al azar (intento {intento + 1}): {[int(fraude[t].sum()) for t in trozos]}")
pos, neg = rng.permutation(np.where(fraude == 1)[0]), rng.permutation(np.where(fraude == 0)[0])
estrat = [np.concatenate([p, n]) for p, n in zip(np.array_split(pos, 5), np.array_split(neg, 5))]
print(f"estratificado:          {[int(fraude[t].sum()) for t in estrat]}")
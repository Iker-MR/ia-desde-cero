import numpy as np
from sklearn.metrics import silhouette_score

rng = np.random.default_rng(1)

# =============================================
# 1. LOS DATOS: 300 clientes de una tienda, SIN etiquetas
#    columnas: [gasto al mes (cientos de €), visitas al mes]
# =============================================
ocasionales = rng.normal([1.5, 2.0], 0.7, (120, 2))
habituales = rng.normal([4.0, 8.0], 0.9, (120, 2))
vip = rng.normal([9.0, 4.0], 0.8, (60, 2))
X = np.vstack([ocasionales, habituales, vip])     # ¡el modelo NO sabe quién es quién!

# Tu función de la práctica pairwise-distances
def pairwise_sq_distances(A, B):
    na = np.sum(A**2, axis=1)
    nb = np.sum(B**2, axis=1)
    sq = na[:, None] + nb[None, :] - 2 * (A @ B.T)
    return np.maximum(sq, 0.0)

# =============================================
# 2. K-MEANS A MANO
#    repetir: (1) cada punto al centro más cercano  (2) cada centro a la media de su grupo
# =============================================
def kmeans(X, k, semilla, verbose=False):
    r = np.random.default_rng(semilla)
    centros = X[r.choice(len(X), k, replace=False)]          # k puntos al azar como centros
    for it in range(1, 101):
        d2 = pairwise_sq_distances(X, centros)                # distancia² de cada punto a cada centro
        grupo = np.argmin(d2, axis=1)                         # paso 1: asignar
        inercia = d2[np.arange(len(X)), grupo].sum()          # suma de distancias² a su centro
        if verbose:
            print(f"vuelta {it}: inercia {inercia:7.1f} | centros {np.round(centros, 1).tolist()}")
        nuevos = np.array([X[grupo == j].mean(axis=0) for j in range(k)])   # paso 2: mover
        if np.allclose(nuevos, centros):
            break
        centros = nuevos
    return centros, grupo, inercia

print("=== K-MEANS (K = 3) VUELTA A VUELTA ===")
centros, grupo, inercia = kmeans(X, 3, semilla=0, verbose=True)
print("\nGrupos encontrados:")
for j in np.argsort(centros[:, 0]):
    print(f"  centro gasto {centros[j, 0] * 100:5.0f} €/mes, {centros[j, 1]:4.1f} visitas -> {np.sum(grupo == j)} clientes")

# =============================================
# 3. ¿CUÁNTOS GRUPOS? Método del codo y silueta
# =============================================
print("\n=== ¿QUÉ K ELEGIR? ===")
for k in range(1, 7):
    c, g, inn = kmeans(X, k, semilla=0)
    sil = f"{silhouette_score(X, g):.2f}" if k > 1 else "  - "
    print(f"K = {k}: inercia {inn:7.1f} | silueta {sil}")

# =============================================
# 4. LA SUERTE DEL PRINCIPIO: mismo K, distintos centros iniciales
# =============================================
print("\n=== K = 3 CON 6 SEMILLAS DISTINTAS ===")
for s in range(6):
    c, g, inn = kmeans(X, 3, semilla=s + 10)
    print(f"semilla {s + 10}: inercia {inn:7.1f} | tamaños de los grupos {sorted(np.bincount(g, minlength=3).tolist())}")
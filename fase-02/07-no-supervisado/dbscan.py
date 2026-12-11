import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

rng = np.random.default_rng(2)

# =============================================
# 1. EL ARO OTRA VEZ (sin etiquetas): k-means vs DBSCAN
#    Medimos con ARI: 1 = grupos idénticos a los reales, 0 = como al azar
# =============================================
ang = rng.uniform(0, 2 * np.pi, 300)
dentro = rng.normal(0, 0.4, (200, 2))
fuera = np.column_stack([3 * np.cos(ang), 3 * np.sin(ang)]) + rng.normal(0, 0.15, (300, 2))
X = np.vstack([dentro, fuera])
real = np.array([0] * 200 + [1] * 300)          # solo para comprobar al final

km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
db = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)
print("=== EL ARO: ¿quién encuentra los grupos reales? ===")
print(f"k-means (K = 2): ARI {adjusted_rand_score(real, km):.2f} | tamaños {np.bincount(km).tolist()}")
print(f"DBSCAN:          ARI {adjusted_rand_score(real, db):.2f} | grupos {len(set(db) - {-1})} | ruido {np.sum(db == -1)}")

# =============================================
# 2. EL RADIO DE DBSCAN (eps): ¿cuánto de cerca es "vecino"?
# =============================================
print("\n=== DBSCAN SEGÚN EL RADIO eps ===")
for eps in [0.1, 0.3, 0.5, 1.0, 3.0]:
    g = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    print(f"eps = {eps:>3}: {len(set(g) - {-1}):>2} grupos | {np.sum(g == -1):>3} puntos de ruido | ARI {adjusted_rand_score(real, g):.2f}")

# =============================================
# 3. DETECTAR CLIENTES RAROS (anomalías)
#    Los 300 clientes de antes + 6 muy raros
# =============================================
clientes = np.vstack([rng.normal([1.5, 2.0], 0.7, (120, 2)),
                      rng.normal([4.0, 8.0], 0.9, (120, 2)),
                      rng.normal([9.0, 4.0], 0.8, (60, 2))])
raros = np.array([[15, 1], [0.5, 14], [12, 12], [7, 0], [14, 7], [6.5, 11]])
X2 = np.vstack([clientes, raros])
g = DBSCAN(eps=1.0, min_samples=5).fit_predict(X2)
print("\n=== DBSCAN PARA DETECTAR CLIENTES RAROS ===")
print(f"grupos normales encontrados: {len(set(g) - {-1})}")
print(f"de los 6 raros, marcados como ruido: {np.sum(g[-6:] == -1)}")
print(f"de los 300 normales, marcados como ruido: {np.sum(g[:-6] == -1)}")

# =============================================
# 4. GRUPOS "SUAVES" (GMM): un cliente entre habitual y VIP
# =============================================
gmm = GaussianMixture(n_components=3, random_state=0).fit(clientes)
km3 = KMeans(n_clusters=3, n_init=10, random_state=0).fit(clientes)
nombre = {int(np.argmin(gmm.means_[:, 0])): "ocasional", int(np.argmax(gmm.means_[:, 0])): "VIP"}
nombre[3 - sum(nombre)] = "habitual"
cliente = [[6.6, 5.8]]
print("\n=== UN CLIENTE AMBIGUO: gasto 660 €/mes, 5,8 visitas ===")
c = km3.predict(cliente)[0]
orden = np.argsort(km3.cluster_centers_[:, 0])              # de menos a más gasto
nombre_km = dict(zip(orden.tolist(), ["ocasional", "habitual", "VIP"]))
print(f"k-means dice: {nombre_km[c]} (100 %, sin dudas)")
p = gmm.predict_proba(cliente)[0]
print("GMM dice:     " + " | ".join(f"{nombre[i]} {p[i]:.0%}" for i in range(3)))
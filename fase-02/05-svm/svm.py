import numpy as np
from sklearn.svm import SVC

rng = np.random.default_rng(3)

# =============================================
# 1. DOS GRUPOS BIEN SEPARADOS: ¿qué puntos deciden la frontera?
# =============================================
A = rng.normal([2, 2], 0.7, (100, 2))
B = rng.normal([-2, -2], 0.7, (100, 2))
X = np.vstack([A, B])
y = np.array([1] * 100 + [0] * 100)

svm = SVC(kernel="linear", C=1000).fit(X, y)
w, b = svm.coef_[0], svm.intercept_[0]
margen = 2 / np.linalg.norm(w)
print("=== SVM LINEAL CON 200 PUNTOS ===")
print(f"Frontera: {w[0]:.2f}*x1 + {w[1]:.2f}*x2 + {b:.2f} = 0")
print(f"Ancho del margen (la 'carretera'): {margen:.2f}")
print(f"Vectores de soporte: {len(svm.support_)} de {len(X)} puntos")
for p in svm.support_vectors_:
    print(f"   punto ({p[0]:5.2f}, {p[1]:5.2f})")

# =============================================
# 2. TIRAR TODOS LOS DEMÁS PUNTOS: ¿cambia algo?
# =============================================
solo_sv = SVC(kernel="linear", C=1000).fit(X[svm.support_], y[svm.support_])
w2, b2 = solo_sv.coef_[0], solo_sv.intercept_[0]
print("\n=== REENTRENADA SOLO CON LOS VECTORES DE SOPORTE ===")
print(f"Frontera: {w2[0]:.2f}*x1 + {w2[1]:.2f}*x2 + {b2:.2f} = 0")

# =============================================
# 3. DATOS MEZCLADOS: el parámetro C (cuánto castigo cada error)
# =============================================
def mezclados(n):
    A = rng.normal([1, 1], 1.2, (n // 2, 2))
    B = rng.normal([-1, -1], 1.2, (n // 2, 2))
    return np.vstack([A, B]), np.array([1] * (n // 2) + [0] * (n // 2))

X_tr, y_tr = mezclados(200)
X_te, y_te = mezclados(1000)
print("\n=== DATOS QUE SE SOLAPAN: efecto de C ===")
for C in [0.01, 1, 100]:
    m = SVC(kernel="linear", C=C).fit(X_tr, y_tr)
    print(f"C = {C:>6}: margen {2 / np.linalg.norm(m.coef_[0]):5.2f} | "
          f"vectores de soporte {len(m.support_):>3} | test {m.score(X_te, y_te):.0%}")

# =============================================
# 4. EL TRUCO DEL KERNEL: el aro otra vez
# =============================================
def aro(n):
    ang = rng.uniform(0, 2 * np.pi, n // 2)
    dentro = rng.normal(0, 0.8, (n // 2, 2))
    fuera = np.column_stack([3 * np.cos(ang), 3 * np.sin(ang)]) + rng.normal(0, 0.6, (n // 2, 2))
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    ruido = rng.uniform(0, 1, n) < 0.10
    y[ruido] = 1 - y[ruido]
    return np.vstack([dentro, fuera]), y

X_tr, y_tr = aro(300)
X_te, y_te = aro(1000)
print("\n=== EL ARO: SVM lineal vs SVM con kernel ===")
for nombre, m in [("lineal", SVC(kernel="linear")), ("kernel RBF", SVC(kernel="rbf"))]:
    m.fit(X_tr, y_tr)
    print(f"{nombre:>11}: test {m.score(X_te, y_te):.0%}")

# A mano: añadir una 3.ª columna = distancia al centro al cuadrado
extra = lambda X: np.column_stack([X, X[:, 0]**2 + X[:, 1]**2])
m = SVC(kernel="linear").fit(extra(X_tr), y_tr)
print(f"lineal + columna x1²+x2²: test {m.score(extra(X_te), y_te):.0%}")
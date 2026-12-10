import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(7)

# =============================================
# 1. LOS DATOS DEL ARO (como en el bloque 1, con 10 % de etiquetas equivocadas)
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

# =============================================
# 2. UN SOLO ÁRBOL SIN LÍMITE: cambia mucho según los datos que le toquen
# =============================================
print("=== 5 ÁRBOLES PROFUNDOS, cada uno con una muestra distinta ===")
punto = np.array([[1.6, 1.0]])          # un punto en la "frontera" del aro
for i in range(5):
    idx = rng.integers(0, len(X_tr), len(X_tr))      # bootstrap: sacar con reemplazo
    a = DecisionTreeClassifier(random_state=i).fit(X_tr[idx], y_tr[idx])
    print(f"árbol {i + 1}: test {a.score(X_te, y_te):.0%} | dice que el punto es {'FUERA' if a.predict(punto)[0] else 'DENTRO'}")

# =============================================
# 3. NUESTRO BOSQUE A MANO: muchos árboles distintos que votan
#    - cada árbol ve una muestra bootstrap de los datos
#    - en cada pregunta solo puede elegir entre algunas columnas al azar
# =============================================
def bosque(X, y, n_arboles):
    arboles = []
    for i in range(n_arboles):
        idx = rng.integers(0, len(X), len(X))
        arboles.append(DecisionTreeClassifier(max_features="sqrt", random_state=i).fit(X[idx], y[idx]))
    return arboles

def votar(arboles, X):
    votos = np.mean([a.predict(X) for a in arboles], axis=0)   # % de árboles que dicen "1"
    return (votos > 0.5).astype(int)

print("\n=== BOSQUE A MANO: test según el número de árboles ===")
for n in [1, 5, 25, 100]:
    b = bosque(X_tr, y_tr, n)
    print(f"{n:>3} árboles: test {np.mean(votar(b, X_te) == y_te):.0%}")

# =============================================
# 4. ¿QUÉ VARIABLES IMPORTAN? Préstamos con 4 columnas, 2 son pura basura
# =============================================
n = 1000
sueldo = rng.uniform(10, 80, n)
deuda = rng.uniform(0, 60, n)
zapato = rng.uniform(36, 46, n)            # número de zapato: NO tiene nada que ver
signo = rng.integers(1, 13, n)             # signo del zodiaco: tampoco
X = np.column_stack([sueldo, deuda, zapato, signo])
y = ((sueldo > 30) & (deuda < 35)).astype(int)
raros = rng.uniform(0, 1, n) < 0.05
y[raros] = 1 - y[raros]

rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X[:800], y[:800])
print(f"\n=== IMPORTANCIA DE VARIABLES (random forest, test {rf.score(X[800:], y[800:]):.0%}) ===")
for nombre, imp in sorted(zip(["sueldo", "deuda", "zapato", "zodiaco"], rf.feature_importances_), key=lambda t: -t[1]):
    print(f"{nombre:>8}: {imp:.0%}  {'#' * int(imp * 50)}")

# =============================================
# 5. DUELO EN EL ARO: recta (logística) vs árbol vs bosque
# =============================================
print("\n=== DUELO EN EL ARO (exactitud en test) ===")
modelos = {
    "regresión logística": LogisticRegression(),
    "árbol sin límite": DecisionTreeClassifier(random_state=0),
    "árbol profundidad 4": DecisionTreeClassifier(max_depth=4, random_state=0),
    "random forest (200)": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=0),
}
for nombre, m in modelos.items():
    m.fit(X_tr, y_tr)
    print(f"{nombre:>20}: train {m.score(X_tr, y_tr):.0%} | test {m.score(X_te, y_te):.0%}")
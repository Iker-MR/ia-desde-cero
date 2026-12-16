import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, KFold, GroupKFold

rng = np.random.default_rng(12)

# =============================================
# 1. CURVAS DE APRENDIZAJE: ¿me compensa conseguir más datos?
# =============================================
def aro(n):
    ang = rng.uniform(0, 2 * np.pi, n // 2)
    dentro = rng.normal(0, 0.8, (n // 2, 2))
    fuera = np.column_stack([3 * np.cos(ang), 3 * np.sin(ang)]) + rng.normal(0, 0.6, (n // 2, 2))
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    r = rng.uniform(0, 1, n) < 0.10
    y[r] = 1 - y[r]
    p = rng.permutation(n)
    return np.vstack([dentro, fuera])[p], y[p]

X_all, y_all = aro(4000)
X_val, y_val = aro(5000)
print("=== CURVAS DE APRENDIZAJE (train | validación) ===")
print("datos  | regresión logística | árbol sin límite")
for n in [20, 100, 500, 4000]:
    X, y = X_all[:n], y_all[:n]
    lr = LogisticRegression().fit(X, y)
    ar = DecisionTreeClassifier(random_state=0).fit(X, y)
    print(f"{n:>6} | {lr.score(X, y):4.0%} | {lr.score(X_val, y_val):4.0%}         "
          f"| {ar.score(X, y):4.0%} | {ar.score(X_val, y_val):4.0%}")

# =============================================
# 2. EL ERROR MÁS TRAICIONERO: elegir columnas ANTES de la validación cruzada
#    100 pacientes, 5.000 columnas de PURO RUIDO, diagnóstico AL AZAR
# =============================================
X = rng.normal(0, 1, (100, 5000))
y = rng.integers(0, 2, 100)
modelo = LogisticRegression(max_iter=1000)
cv = KFold(5, shuffle=True, random_state=0)

print("\n=== 5.000 COLUMNAS DE RUIDO, ETIQUETAS AL AZAR ===")
mejores = SelectKBest(f_classif, k=20).fit(X, y)              # ¡mira TODOS los datos, también los de test!
mal = cross_val_score(modelo, mejores.transform(X), y, cv=cv)
print(f"MAL (elijo las 20 'mejores' columnas con todos los datos y luego valido): {mal.mean():.0%}")
bien = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), modelo), X, y, cv=cv)
print(f"BIEN (elijo las columnas DENTRO de cada trozo, solo con su train):       {bien.mean():.0%}")

# =============================================
# 3. EL MISMO PACIENTE EN TRAIN Y EN TEST
#    50 pacientes, 10 análisis de cada uno. El diagnóstico NO depende de los análisis.
# =============================================
pacientes = np.repeat(np.arange(50), 10)
base = rng.normal(0, 3, (50, 4))                              # cada paciente tiene "su" perfil
X = base[pacientes] + rng.normal(0, 0.3, (500, 4))            # sus 10 análisis se parecen mucho
y = rng.integers(0, 2, 50)[pacientes]                         # diagnóstico al azar (sin relación real)
knn = KNeighborsClassifier(n_neighbors=1)
print("\n=== 500 ANÁLISIS DE 50 PACIENTES (diagnóstico sin relación real) ===")
print(f"reparto al azar por filas:      {cross_val_score(knn, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean():.0%}")
print(f"reparto por pacientes (grupos): {cross_val_score(knn, X, y, cv=GroupKFold(5), groups=pacientes).mean():.0%}")
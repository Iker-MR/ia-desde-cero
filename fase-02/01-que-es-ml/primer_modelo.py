import numpy as np

rng = np.random.default_rng(42)

# =============================================
# 1. LOS DATOS: 500 alumnos -> [horas de estudio, horas de sueño] y si aprobaron
# =============================================
n_aprob, n_susp = 350, 150                       # 70 % aprueban
aprobados = rng.normal([6, 7], [1.2, 1.0], (n_aprob, 2))
suspensos = rng.normal([2.5, 5], [1.2, 1.0], (n_susp, 2))
X = np.vstack([aprobados, suspensos])
y = np.array([1] * n_aprob + [0] * n_susp)       # 1 = aprueba, 0 = suspende

# Separar: 80 % para aprender, 20 % para examinar al modelo (datos que NO ha visto)
orden = rng.permutation(len(y))
X, y = X[orden], y[orden]
X_train, y_train = X[:400], y[:400]
X_test, y_test = X[400:], y[400:]

def precision(pred, real):
    return np.mean(pred == real)

# =============================================
# 2. EL LISTÓN MÍNIMO (baseline): decir siempre lo más común
# =============================================
mas_comun = np.bincount(y_train).argmax()
pred_base = np.full(len(y_test), mas_comun)
print("=== BASELINE: decir siempre 'aprueba' ===")
print(f"Precisión: {precision(pred_base, y_test):.0%}")

# =============================================
# 3. NUESTRO PRIMER MODELO: el centroide más cercano
# =============================================
class CentroideMasCercano:
    def fit(self, X, y):
        """APRENDER = calcular el punto medio (centroide) de cada clase."""
        self.clases = np.unique(y)
        self.centroides = np.array([X[y == c].mean(axis=0) for c in self.clases])
        return self

    def predict(self, X):
        """PREDECIR = ¿a qué centroide estás más cerca? (distancia L2, lección 1.14)"""
        dist = np.linalg.norm(X[:, None, :] - self.centroides[None, :, :], axis=2)
        return self.clases[dist.argmin(axis=1)]

modelo = CentroideMasCercano().fit(X_train, y_train)
print("\n=== CENTROIDE MÁS CERCANO ===")
for c, centro in zip(modelo.clases, modelo.centroides):
    nombre = "aprobados" if c == 1 else "suspensos"
    print(f"Centroide de {nombre}: estudio {centro[0]:.1f} h | sueño {centro[1]:.1f} h")
print(f"Precisión en el examen: {precision(modelo.predict(X_test), y_test):.0%}")

nuevo = np.array([[4.5, 6.0]])
print(f"Alumno nuevo (4,5 h de estudio, 6 h de sueño): {'aprueba' if modelo.predict(nuevo)[0] == 1 else 'suspende'}")

# =============================================
# 4. DONDE FALLA: una clase dentro y otra alrededor (un aro)
# =============================================
ang = rng.uniform(0, 2 * np.pi, 300)
dentro = rng.normal(0, 0.5, (300, 2))
fuera = np.column_stack([3 * np.cos(ang), 3 * np.sin(ang)]) + rng.normal(0, 0.3, (300, 2))
X2 = np.vstack([dentro, fuera])
y2 = np.array([0] * 300 + [1] * 300)
modelo2 = CentroideMasCercano().fit(X2, y2)
print("\n=== DATOS EN FORMA DE ARO (una clase dentro de la otra) ===")
print(f"Centroides: dentro {np.round(modelo2.centroides[0], 2) + 0.0} | aro {np.round(modelo2.centroides[1], 2) + 0.0}")
print(f"Precisión: {precision(modelo2.predict(X2), y2):.0%}")
import numpy as np
from sklearn.datasets import load_iris, load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

def softmax(Z):
    """Convierte las puntuaciones de cada clase en probabilidades que suman 1 (lección 1.06)."""
    Z = Z - Z.max(axis=1, keepdims=True)       # el truco de estabilidad de la 1.13
    e = np.exp(Z)
    return e / e.sum(axis=1, keepdims=True)

# =============================================
# 1. DESDE CERO: 3 tipos de flor (iris) con 4 medidas cada una
# =============================================
iris = load_iris()
X_tr, X_te, y_tr, y_te = train_test_split(iris.data, iris.target, test_size=0.3, random_state=0)
media, desv = X_tr.mean(axis=0), X_tr.std(axis=0)
X_tr, X_te = (X_tr - media) / desv, (X_te - media) / desv

clases = 3
W = np.zeros((4, clases))                       # un peso por medida Y por clase
b = np.zeros(clases)
Y_tr = np.eye(clases)[y_tr]                     # one-hot: clase 2 -> [0, 0, 1]

for paso in range(2000):
    P = softmax(X_tr @ W + b)                   # probabilidades de cada clase
    error = P - Y_tr                            # ¡otra vez: predicción - real!
    W -= 0.1 * X_tr.T @ error / len(y_tr)
    b -= 0.1 * error.mean(axis=0)

P_te = softmax(X_te @ W + b)
print("=== IRIS DESDE CERO (softmax) ===")
print(f"Exactitud en el test: {np.mean(P_te.argmax(axis=1) == y_te):.0%}")
print(f"Flor 0 del test -> probabilidades {np.round(P_te[0], 3)} (suman {P_te[0].sum():.2f})")
print(f"                   es una '{iris.target_names[y_te[0]]}'")

# =============================================
# 2. CON SCIKIT-LEARN: dígitos escritos a mano (imágenes de 8x8 = 64 píxeles)
# =============================================
digitos = load_digits()
X_tr, X_te, y_tr, y_te = train_test_split(digitos.data, digitos.target, test_size=0.3, random_state=0)

modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
modelo.fit(X_tr, y_tr)
pred = modelo.predict(X_te)

print("\n=== DÍGITOS CON SCIKIT-LEARN ===")
print(f"Imágenes: {len(digitos.data)} | píxeles por imagen: {digitos.data.shape[1]} | clases: 10")
reg = modelo[-1]
print(f"Pesos del modelo: {reg.coef_.size} + {reg.intercept_.size} sesgos")
print(f"Exactitud en el test: {np.mean(pred == y_te):.1%}")

cm = confusion_matrix(y_te, pred)
np.fill_diagonal(cm, 0)                         # quitamos los aciertos para ver los errores
real, dijo = np.unravel_index(cm.argmax(), cm.shape)
print(f"Confusión más repetida: un {real} que el modelo leyó como {dijo} ({cm.max()} veces)")

probs = modelo.predict_proba(X_te[:1])[0]
print(f"\nPrimera imagen del test (es un {y_te[0]}): el modelo dice {probs.argmax()} con un {probs.max():.1%}")
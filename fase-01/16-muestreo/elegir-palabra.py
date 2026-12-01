import numpy as np

rng = np.random.default_rng(1)

# "El cielo es ..." -> puntuaciones (logits) que da el modelo a cada palabra
palabras = np.array(["azul", "gris", "bonito", "oscuro", "naranja", "verde", "pizza"])
logits = np.array([4.0, 2.5, 2.0, 1.5, 1.0, -0.5, -2.0])

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def mostrar(titulo, probs):
    print(f"\n{titulo}")
    for p, pr in zip(palabras, probs):
        if pr > 0:
            print(f"  {p:>8}: {pr:6.1%}  {'█' * int(pr * 40)}")
    muestras = rng.choice(palabras, size=10_000, p=probs)
    print(f"  -> en 10.000 frases, 'pizza' sale {np.sum(muestras == 'pizza')} veces")

# =============================================
# 1. TEMPERATURA: dividir los logits antes de la softmax
# =============================================
print("=== TEMPERATURA ===")
for T in [0.5, 1.0, 2.0]:
    mostrar(f"Temperatura {T}:", softmax(logits / T))

# =============================================
# 2. TOP-K: quedarse solo con las k palabras más probables
# =============================================
def top_k(probs, k):
    corte = np.sort(probs)[-k]                 # la k-ésima probabilidad más alta
    filtradas = np.where(probs >= corte, probs, 0)
    return filtradas / filtradas.sum()         # repartir de nuevo hasta sumar 1

print("\n=== TOP-K ===")
mostrar("Top-k = 3 (temperatura 1):", top_k(softmax(logits), 3))

# =============================================
# 3. TOP-P: quedarse con las más probables hasta sumar p
# =============================================
def top_p(probs, p):
    orden = np.argsort(probs)[::-1]            # de más a menos probable
    acumulado = np.cumsum(probs[orden])
    cuantas = np.searchsorted(acumulado, p) + 1
    filtradas = np.zeros_like(probs)
    filtradas[orden[:cuantas]] = probs[orden[:cuantas]]
    return filtradas / filtradas.sum()

print("\n=== TOP-P = 0,9 CON DISTINTAS TEMPERATURAS ===")
for T in [0.5, 1.0, 2.0]:
    filtradas = top_p(softmax(logits / T), 0.9)
    print(f"Temperatura {T}: quedan {np.sum(filtradas > 0)} palabras -> {', '.join(palabras[filtradas > 0])}")
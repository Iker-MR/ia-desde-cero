import numpy as np

rng = np.random.default_rng(0)
np.seterr(all="ignore")                           # sin avisos si los números explotan

# =============================================
# 1. LOS DATOS: 50 personas -> años de experiencia y sueldo (miles de €)
# =============================================
anios = rng.uniform(0, 10, 50)
sueldo = 20 + 3 * anios + rng.normal(0, 2, 50)     # regla real (el modelo NO la sabe)

# =============================================
# 2. EL MODELO: sueldo = w · años + b
#    w = cuánto sube por cada año | b = el sueldo de partida
# =============================================
def predecir(x, w, b):
    return w * x + b

def mse(w, b):
    return np.mean((predecir(anios, w, b) - sueldo) ** 2)

# =============================================
# 3. DESCENSO DEL GRADIENTE (lo mismo que hace una red neuronal)
# =============================================
def entrenar(tasa, pasos=2000, mostrar=()):
    w, b = 0.0, 0.0
    n = len(anios)
    for paso in range(1, pasos + 1):
        error = predecir(anios, w, b) - sueldo
        grad_w = 2 / n * np.sum(error * anios)    # derivada del MSE respecto a w
        grad_b = 2 / n * np.sum(error)            # derivada del MSE respecto a b
        w -= tasa * grad_w
        b -= tasa * grad_b
        if paso in mostrar:
            print(f"  paso {paso:>4}: w = {w:9.3g} | b = {b:9.3g} | MSE = {mse(w, b):9.3g}")
        if not np.isfinite(w):
            print(f"  paso {paso:>4}: ¡los números se han disparado a infinito!")
            break
    return w, b

print("=== DESCENSO DEL GRADIENTE (tasa 0,01) ===")
w, b = entrenar(0.01, mostrar=(1, 10, 100, 500, 2000))

# =============================================
# 4. COMPARAR CON LA FÓRMULA DIRECTA (ecuación normal, lección 1.17)
# =============================================
A = np.column_stack([anios, np.ones(50)])
w_exacto, b_exacto = np.linalg.solve(A.T @ A, A.T @ sueldo)
print("\n=== ECUACIÓN NORMAL (fórmula directa) ===")
print(f"  w = {w_exacto:.2f} | b = {b_exacto:.2f} | MSE = {mse(w_exacto, b_exacto):.2f}")

print(f"\nPredicción para 5 años de experiencia: {predecir(5, w, b):.1f} mil €")

# =============================================
# 5. ¿Y SI LA TASA DE APRENDIZAJE ES 4 VECES MAYOR?
# =============================================
print("\n=== DESCENSO DEL GRADIENTE (tasa 0,04) ===")
entrenar(0.04, mostrar=(1, 5, 10, 20))
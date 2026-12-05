import numpy as np

rng = np.random.default_rng(1)

def realidad(x):
    """La regla real que el modelo NO conoce (una ola)."""
    return np.sin(2 * np.pi * x)

def datos(n):
    x = rng.uniform(0, 1, n)
    return x, realidad(x) + rng.normal(0, 0.2, n)    # + ruido de medida

# Tres montones de datos DISTINTOS
x_train, y_train = datos(15)    # para aprender
x_val, y_val = datos(50)        # para elegir el modelo
x_test, y_test = datos(50)      # para el examen final (solo al final)

def mse(modelo, x, y):
    return np.mean((modelo(x) - y) ** 2)

# =============================================
# 1. CURVAS CADA VEZ MÁS FLEXIBLES (polinomios de grado 1, 3, 9 y 14)
# =============================================
print("=== ERROR (MSE) SEGÚN LA FLEXIBILIDAD DEL MODELO ===")
print("grado | entrenamiento | validación")
modelos = {}
for grado in [1, 3, 9, 14]:
    modelo = np.polynomial.Polynomial.fit(x_train, y_train, grado)
    modelos[grado] = modelo
    print(f"{grado:>5} | {mse(modelo, x_train, y_train):>13.4f} | {mse(modelo, x_val, y_val):>10.4f}")

# =============================================
# 2. ELEGIR CON LA VALIDACIÓN Y EXAMINAR UNA SOLA VEZ CON EL TEST
# =============================================
mejor = min(modelos, key=lambda g: mse(modelos[g], x_val, y_val))
print(f"\nLa validación elige el grado {mejor}")
print(f"Examen final (test) del grado {mejor}: MSE {mse(modelos[mejor], x_test, y_test):.4f}")
print(f"Ruido de las medidas (MSE imposible de bajar): {0.2 ** 2:.4f}")

# =============================================
# 3. ¿QUÉ PREDICE CADA MODELO ENTRE LOS PUNTOS?
# =============================================
print("\n=== PREDICCIONES EN PUNTOS NUEVOS ===")
print("   x   | realidad | grado 1 | grado 3 | grado 14")
for x in [0.05, 0.25, 0.5, 0.75, 0.97]:
    print(f" {x:.2f}  | {realidad(x):+8.2f} | {modelos[1](x):+7.2f} | {modelos[3](x):+7.2f} | {modelos[14](x):+8.2f}")
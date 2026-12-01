import numpy as np

# =============================================
# 6 pisos: metros cuadrados -> precio (miles de euros)
# =============================================
metros = np.array([50, 60, 70, 80, 90, 100], dtype=float)
precio = np.array([160, 165, 205, 225, 250, 275], dtype=float)

# precio = base + por_metro * metros  ->  A @ [base, por_metro] = precio
A = np.column_stack([np.ones(6), metros])     # columna de 1 (la base) y los metros
print(f"A tiene {A.shape[0]} ecuaciones y {A.shape[1]} incógnitas")

def error_cuadratico(x):
    """MSE: la media de los errores al cuadrado (lo que minimizan los mínimos cuadrados)."""
    return np.mean((A @ x - precio) ** 2)

# =============================================
# 1. Intento 1: usar solo 2 pisos (solución exacta para esos 2)
# =============================================
x_dos = np.linalg.solve(A[:2], precio[:2])
print("\n=== SOLO CON LOS 2 PRIMEROS PISOS ===")
print(f"base = {x_dos[0]:.1f} | por metro = {x_dos[1]:.2f}")
print(f"MSE en los 6 pisos: {error_cuadratico(x_dos):.1f}")

# =============================================
# 2. MÍNIMOS CUADRADOS: la recta que MENOS se equivoca con todos
# =============================================
# Ecuaciones normales: (At·A) x = At·b   (At = A traspuesta, A.T)
x_normal = np.linalg.solve(A.T @ A, A.T @ precio)
x_lstsq = np.linalg.lstsq(A, precio, rcond=None)[0]
print("\n=== MÍNIMOS CUADRADOS (los 6 pisos) ===")
print(f"Ecuaciones normales: base = {x_normal[0]:.1f} | por metro = {x_normal[1]:.2f}")
print(f"np.linalg.lstsq:     base = {x_lstsq[0]:.1f} | por metro = {x_lstsq[1]:.2f}")
print(f"MSE en los 6 pisos: {error_cuadratico(x_normal):.1f}")
print(f"Predicción para 75 m²: {x_normal[0] + x_normal[1] * 75:.0f} mil €")

# =============================================
# 3. COLUMNAS CASI IGUALES: metros² y pies² del mismo piso
# =============================================
rng = np.random.default_rng(0)
pies = metros * 10.764 + rng.normal(0, 0.01, 6)          # la misma información
A2 = np.column_stack([np.ones(6), metros, pies])
print("\n=== METROS Y PIES (columnas casi iguales) ===")
print(f"Número de condición de At·A: {np.linalg.cond(A2.T @ A2):.1e}")

x_mal = np.linalg.solve(A2.T @ A2, A2.T @ precio)
print(f"Sin regularizar: por metro = {x_mal[1]:9.2f} | por pie = {x_mal[2]:8.2f}")

# RIDGE: sumar un poco (lam) a la diagonal -> (At·A + lam·I) x = At·b
lam = 1.0
x_ridge = np.linalg.solve(A2.T @ A2 + lam * np.eye(3), A2.T @ precio)
print(f"Con ridge (1):   por metro = {x_ridge[1]:9.2f} | por pie = {x_ridge[2]:8.2f}")
print(f"Número de condición con ridge: {np.linalg.cond(A2.T @ A2 + lam * np.eye(3)):.1e}")

# Un piso nuevo de 75 m² (en el anuncio, los pies vienen redondeados: 807)
nuevo = np.array([1, 75, 807])
print(f"\nPiso nuevo de 75 m²: sin regularizar {nuevo @ x_mal:.0f} mil € | con ridge {nuevo @ x_ridge:.0f} mil €")
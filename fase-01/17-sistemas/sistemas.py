import numpy as np

# =============================================
# 1. LA CAFETERÍA: Ax = b
# =============================================
# 3 cafés + 2 croissants = 8,50 €
# 1 café  + 1 croissant  = 3,50 €
A = np.array([[3.0, 2.0],
              [1.0, 1.0]])
b = np.array([8.50, 3.50])

x = np.linalg.solve(A, b)
print("=== LA CAFETERÍA ===")
print(f"Café: {x[0]:.2f} € | Croissant: {x[1]:.2f} €")
print(f"Comprobación A @ x = {A @ x}  (debería ser {b})")

# =============================================
# 2. ELIMINACIÓN DE GAUSS hecha a mano
# =============================================
def gauss(A, b):
    A, b = A.astype(float).copy(), b.astype(float).copy()
    n = len(b)
    # Bajada: hacer ceros debajo de la diagonal
    for col in range(n):
        fila_max = col + np.argmax(np.abs(A[col:, col]))     # pivote: el más grande
        A[[col, fila_max]], b[[col, fila_max]] = A[[fila_max, col]], b[[fila_max, col]]
        for fila in range(col + 1, n):
            factor = A[fila, col] / A[col, col]
            A[fila] -= factor * A[col]
            b[fila] -= factor * b[col]
    # Subida: despejar desde la última incógnita hacia arriba
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x

print("\n=== GAUSS A MANO vs NUMPY (3 incógnitas) ===")
A3 = np.array([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
b3 = np.array([8, -11, -3])
print(f"Gauss a mano: {gauss(A3, b3)}")
print(f"np.linalg:    {np.linalg.solve(A3, b3)}")

# =============================================
# 3. UN SISTEMA IMPOSIBLE
# =============================================
print("\n=== SISTEMA IMPOSIBLE ===")
# 1 café + 1 croissant = 3 €   y   2 cafés + 2 croissants = 7 €
A_mal = np.array([[1.0, 1.0], [2.0, 2.0]])
b_mal = np.array([3.0, 7.0])
try:
    print(np.linalg.solve(A_mal, b_mal))
except np.linalg.LinAlgError as e:
    print(f"numpy dice: {e}")

# =============================================
# 4. NÚMERO DE CONDICIÓN: rectas casi paralelas
# =============================================
print("\n=== RECTAS CASI PARALELAS ===")
A_casi = np.array([[1.0, 1.0], [1.0, 1.0001]])
for b_casi in [np.array([2.0, 2.0]), np.array([2.0, 2.0001])]:
    print(f"b = {b_casi} -> solución x = {np.round(np.linalg.solve(A_casi, b_casi), 4)}")
print(f"Número de condición: cafetería {np.linalg.cond(A):.0f} | casi paralelas {np.linalg.cond(A_casi):,.0f}".replace(",", "."))
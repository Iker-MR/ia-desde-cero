import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression

rng = np.random.default_rng(8)

# =============================================
# 1. UNA COLUMNA NUEVA: el % del sueldo que se va en deudas
#    Regla real del banco: conceder si deuda_anual / sueldo < 0,35
# =============================================
def prestamos(n):
    sueldo = rng.uniform(15000, 90000, n)
    deuda = rng.uniform(0, 40000, n)                  # euros de deuda al año
    y = (deuda / sueldo < 0.35).astype(int)
    return sueldo, deuda, y

s_tr, d_tr, y_tr = prestamos(500)
s_te, d_te, y_te = prestamos(2000)

print("=== ÁRBOL DE PROFUNDIDAD 2: ¿conceder el préstamo? ===")
arbol1 = DecisionTreeClassifier(max_depth=2, random_state=0)
arbol1.fit(np.column_stack([s_tr, d_tr]), y_tr)
print(f"columnas [sueldo, deuda]:          test {arbol1.score(np.column_stack([s_te, d_te]), y_te):.0%}")
arbol2 = DecisionTreeClassifier(max_depth=2, random_state=0)
arbol2.fit(np.column_stack([s_tr, d_tr, d_tr / s_tr]), y_tr)
print(f"columnas [sueldo, deuda, ratio]:   test {arbol2.score(np.column_stack([s_te, d_te, d_te / s_te]), y_te):.0%}")
print(f"primera pregunta del árbol: columna {['sueldo', 'deuda', 'ratio'][arbol2.tree_.feature[0]]} <= {arbol2.tree_.threshold[0]:.3f}")

# =============================================
# 2. LA HORA ES UN RELOJ: ¿estará lleno el bar?
#    El bar se llena de 22:00 a 2:00
# =============================================
def bar(n):
    hora = rng.uniform(0, 24, n)
    lleno = ((hora >= 22) | (hora < 2)).astype(int)
    return hora, lleno

h_tr, l_tr = bar(500)
h_te, l_te = bar(2000)
reloj = lambda h: np.column_stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)])

print("\n=== REGRESIÓN LOGÍSTICA: ¿bar lleno según la hora? ===")
m1 = LogisticRegression().fit(h_tr.reshape(-1, 1), l_tr)
print(f"columna [hora]:              test {m1.score(h_te.reshape(-1, 1), l_te):.0%}"
      f" | dice 'lleno' el {m1.predict(h_te.reshape(-1, 1)).mean():.0%} de las veces")
m2 = LogisticRegression(C=100).fit(reloj(h_tr), l_tr)
print(f"columnas [seno, coseno]:     test {m2.score(reloj(h_te), l_te):.0%}"
      f" | dice 'lleno' el {m2.predict(reloj(h_te)).mean():.0%} de las veces")
print(f"distancia 23:00 - 01:00 -> con la hora: {abs(23 - 1)} | en el reloj: {np.linalg.norm(reloj(np.array([23.0])) - reloj(np.array([1.0]))):.2f}")
print(f"distancia 11:00 - 13:00 -> con la hora: {abs(11 - 13)} | en el reloj: {np.linalg.norm(reloj(np.array([11.0])) - reloj(np.array([13.0]))):.2f}")

# =============================================
# 3. CATEGORÍAS: la ciudad de un piso
#    Precio por m² real: Sevilla 2.000 | Madrid 4.500 | Bilbao 3.000 | Barcelona 4.200
# =============================================
ciudades = ["Sevilla", "Madrid", "Bilbao", "Barcelona"]
precio_m2 = np.array([2000, 4500, 3000, 4200])
def pisos(n):
    c = rng.integers(0, 4, n)
    m2 = rng.uniform(40, 150, n)
    precio = precio_m2[c] * m2 + rng.normal(0, 20000, n)
    return c, m2, precio

c_tr, m_tr, p_tr = pisos(400)
c_te, m_te, p_te = pisos(1000)
etiqueta = lambda c, m: np.column_stack([m, c])                          # Sevilla=0, Madrid=1...
onehot = lambda c, m: np.column_stack([m[:, None] * np.eye(4)[c]])        # m² de cada ciudad en su columna

print("\n=== REGRESIÓN LINEAL: precio de un piso (R² en test) ===")
r1 = LinearRegression().fit(etiqueta(c_tr, m_tr), p_tr)
print(f"ciudad como número 0-3:          R² {r1.score(etiqueta(c_te, m_te), p_te):.2f}")
r2 = LinearRegression().fit(onehot(c_tr, m_tr), p_tr)
print(f"una columna por ciudad (one-hot): R² {r2.score(onehot(c_te, m_te), p_te):.2f}")
print("precio por m² aprendido: " + " | ".join(f"{c} {w:,.0f} €".replace(",", ".") for c, w in zip(ciudades, r2.coef_)))
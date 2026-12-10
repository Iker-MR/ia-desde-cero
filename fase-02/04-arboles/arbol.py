import numpy as np

rng = np.random.default_rng(5)

# =============================================
# 1. GINI: ¿cómo de MEZCLADO está un grupo? (0 = puro, 0,5 = mitad y mitad)
# =============================================
def gini(y):
    if len(y) == 0:
        return 0.0
    p = np.mean(y)                       # proporción de "sí"
    return 1 - p**2 - (1 - p)**2

print("=== GINI ===")
for grupo in [[1] * 10, [1] * 9 + [0], [1] * 5 + [0] * 5]:
    print(f"{sum(grupo)} sí y {len(grupo) - sum(grupo)} no -> gini {gini(np.array(grupo)):.2f}")

# =============================================
# 2. LOS DATOS: 300 solicitudes de préstamo -> [sueldo (miles €/año), deuda (%)]
#    Regla real del banco: sí si sueldo > 30 y deuda < 35 (con un 5 % de casos raros)
# =============================================
n = 300
X = np.column_stack([rng.uniform(10, 80, n), rng.uniform(0, 60, n)])
y = ((X[:, 0] > 30) & (X[:, 1] < 35)).astype(int)
raros = rng.uniform(0, 1, n) < 0.05
y[raros] = 1 - y[raros]
nombres = ["sueldo", "deuda"]

# =============================================
# 3. LA MEJOR PREGUNTA: probar todas y quedarse con la que más reduce el gini
# =============================================
def mejor_pregunta(X, y):
    mejor = (None, None, gini(y))        # (columna, umbral, gini después)
    for col in range(X.shape[1]):
        for umbral in np.unique(X[:, col]):
            izq, der = y[X[:, col] <= umbral], y[X[:, col] > umbral]
            g = (len(izq) * gini(izq) + len(der) * gini(der)) / len(y)   # media ponderada
            if g < mejor[2]:
                mejor = (col, umbral, g)
    return mejor

# =============================================
# 4. EL ÁRBOL: hacer la mejor pregunta, partir en dos y repetir en cada mitad
# =============================================
def construir(X, y, prof_max, prof=0):
    col, umbral, _ = mejor_pregunta(X, y)
    if prof == prof_max or col is None or gini(y) == 0:
        return {"hoja": int(round(np.mean(y))), "n": len(y)}           # decisión final
    m = X[:, col] <= umbral
    return {"col": col, "umbral": umbral,
            "si": construir(X[m], y[m], prof_max, prof + 1),
            "no": construir(X[~m], y[~m], prof_max, prof + 1)}

def predecir(nodo, x):
    while "hoja" not in nodo:
        nodo = nodo["si"] if x[nodo["col"]] <= nodo["umbral"] else nodo["no"]
    return nodo["hoja"]

def dibujar(nodo, sangria=""):
    if "hoja" in nodo:
        print(f"{sangria}-> {'CONCEDER' if nodo['hoja'] else 'DENEGAR'} ({nodo['n']} casos)")
        return
    print(f"{sangria}¿{nombres[nodo['col']]} <= {nodo['umbral']:.1f}?")
    print(f"{sangria}  sí:"); dibujar(nodo["si"], sangria + "    ")
    print(f"{sangria}  no:"); dibujar(nodo["no"], sangria + "    ")

arbol = construir(X, y, prof_max=2)
print("\n=== ÁRBOL DEL BANCO (profundidad 2) ===")
dibujar(arbol)
aciertos = np.mean([predecir(arbol, x) == t for x, t in zip(X, y)])
print(f"Exactitud: {aciertos:.0%}")

# =============================================
# 5. EL ARO DE LA 2.01 (donde el centroide sacó 56 %): ¿qué profundidad?
# =============================================
def aro(n):
    ang = rng.uniform(0, 2 * np.pi, n // 2)
    dentro = rng.normal(0, 0.8, (n // 2, 2))
    fuera = np.column_stack([3 * np.cos(ang), 3 * np.sin(ang)]) + rng.normal(0, 0.6, (n // 2, 2))
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    ruido = rng.uniform(0, 1, n) < 0.10              # un 10 % de etiquetas equivocadas
    y[ruido] = 1 - y[ruido]
    return np.vstack([dentro, fuera]), y

X_tr, y_tr = aro(300)
X_te, y_te = aro(300)
print("\n=== DATOS EN ARO: train vs test según la profundidad ===")
for prof in [1, 3, 4, 15]:
    a = construir(X_tr, y_tr, prof)
    tr = np.mean([predecir(a, x) == t for x, t in zip(X_tr, y_tr)])
    te = np.mean([predecir(a, x) == t for x, t in zip(X_te, y_te)])
    print(f"profundidad {prof:>2}: train {tr:.0%} | test {te:.0%}")
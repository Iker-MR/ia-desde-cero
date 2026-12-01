import numpy as np

rng = np.random.default_rng(3)

# Dos montañas rusas: un cuenco (convexa) y una cordillera (no convexa)
def cuenco(x):     return (x - 3) ** 2 + 1
def d_cuenco(x):   return 2 * (x - 3)
def cordillera(x): return x**4 - 4 * x**2 + x
def d_cordillera(x): return 4 * x**3 - 8 * x + 1

def descenso(derivada, x, tasa=0.01, pasos=2000):
    for _ in range(pasos):
        x = x - tasa * derivada(x)
    return x

# =============================================
# 1. ¿Dónde acaba el descenso según desde dónde empiece?
# =============================================
salidas = rng.uniform(-3, 3, 10)
print("=== 10 SALIDAS AL AZAR ENTRE -3 Y 3 ===")
for nombre, f, df in [("Cuenco", cuenco, d_cuenco), ("Cordillera", cordillera, d_cordillera)]:
    finales = [round(float(descenso(df, x0)), 2) for x0 in salidas]
    distintos = sorted(set(finales))
    print(f"{nombre:>10}: acaba en {len(distintos)} sitio(s) distinto(s) -> {distintos}")
    print(f"{'':>10}  altura en cada uno: {[round(float(f(x)), 2) for x in distintos]}")

# =============================================
# 2. LA PRUEBA DE LA CUERDA: ¿la cuerda queda siempre por encima?
# =============================================
print("\n=== PRUEBA DE LA CUERDA (10.000 parejas de puntos) ===")
for nombre, f in [("Cuenco", cuenco), ("Cordillera", cordillera)]:
    a, b = rng.uniform(-3, 3, 10_000), rng.uniform(-3, 3, 10_000)
    curva_en_medio = f((a + b) / 2)
    cuerda_en_medio = (f(a) + f(b)) / 2
    fallos = np.sum(curva_en_medio > cuerda_en_medio + 1e-9)
    print(f"{nombre:>10}: la curva se sale por encima de la cuerda {fallos} veces")

# =============================================
# 3. NEWTON vs DESCENSO DEL GRADIENTE en un valle estrecho: f(x, y) = x² + 10·y²
# =============================================
def gradiente(p):  return np.array([2 * p[0], 20 * p[1]])
hessiana = np.array([[2.0, 0.0], [0.0, 20.0]])   # la "curvatura" en cada dirección

def contar_pasos(metodo):
    p = np.array([5.0, 5.0])
    for paso in range(1, 10_000):
        if metodo == "gradiente":
            p = p - 0.09 * gradiente(p)
        else:                                      # Newton: usa también la curvatura
            p = p - np.linalg.solve(hessiana, gradiente(p))
        if np.linalg.norm(p) < 1e-6:
            return paso
    return None

print("\n=== LLEGAR AL MÍNIMO (0, 0) DESDE (5, 5) ===")
print(f"Descenso del gradiente: {contar_pasos('gradiente')} pasos")
print(f"Newton:                 {contar_pasos('newton')} paso(s)")
import numpy as np

rng = np.random.default_rng(0)
n = 2000

def cerca_del_aro(p, radio=2.0, margen=0.3):
    """% de puntos a menos de 'margen' del aro de radio 2."""
    r = np.linalg.norm(p, axis=1)
    return np.mean(np.abs(r - radio) < margen)

def dibujo(p, titulo):
    """Dibujo en texto: cada carácter es una casilla; más puntos, más oscuro."""
    print(titulo)
    H, _, _ = np.histogram2d(p[:, 1], p[:, 0], bins=(11, 23), range=[[-3.5, 3.5], [-3.5, 3.5]])
    tonos = " .:*#"
    for fila in H[::-1]:
        print("   " + "".join(tonos[min(int(v / 6), 4)] for v in fila))

# =============================================
# 1. LOS DATOS: 2.000 puntos sobre un aro de radio 2 (nuestra "imagen")
# =============================================
angulo = rng.uniform(0, 2 * np.pi, n)
datos = np.column_stack([2 * np.cos(angulo), 2 * np.sin(angulo)]) + rng.normal(0, 0.05, (n, 2))
print(f"Datos originales: {cerca_del_aro(datos):.0%} de los puntos cerca del aro")
dibujo(datos, "")

# =============================================
# 2. IDA: ensuciar con ruido poco a poco (fácil)
# =============================================
x = datos.copy()
for paso in range(50):
    x = np.sqrt(0.95) * x + np.sqrt(0.05) * rng.normal(0, 1, (n, 2))   # encoger un poco + ruido
print(f"\nTras 50 pasos de ruido: {cerca_del_aro(x):.0%} cerca del aro")
dibujo(x, "")

# =============================================
# 3. VUELTA: Langevin. Desde ruido puro, pasos "hacia los datos" + un poco de azar
# =============================================
def score(p, radio=2.0, grosor=0.15):
    """Hacia dónde está el aro desde cada punto (en un modelo real, esto lo APRENDE una red)."""
    r = np.linalg.norm(p, axis=1, keepdims=True) + 1e-9
    return -(r - radio) / grosor**2 * (p / r)

paso_tam = 0.002
x = rng.normal(0, 1, (n, 2))                     # ruido puro
for paso in range(1, 301):
    x = x + paso_tam * score(x) + np.sqrt(2 * paso_tam) * rng.normal(0, 1, (n, 2))
    if paso in (10, 50, 300):
        print(f"\nLangevin, paso {paso:>3}: {cerca_del_aro(x):.0%} cerca del aro")
dibujo(x, "")
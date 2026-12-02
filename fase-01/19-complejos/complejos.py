import cmath
import math

# =============================================
# 1. UN NÚMERO COMPLEJO ES UNA FLECHA EN UN PLANO
# =============================================
z = 3 + 4j                      # en Python, la i se escribe j
print("=== LA FLECHA 3 + 4i ===")
print(f"Parte real (derecha): {z.real} | parte imaginaria (arriba): {z.imag}")
print(f"Longitud: {abs(z)}  (Pitágoras: raíz de 9 + 16)")
print(f"Ángulo:   {math.degrees(cmath.phase(z)):.1f} grados")

# =============================================
# 2. MULTIPLICAR POR i = GIRAR 90 GRADOS
# =============================================
print("\n=== MULTIPLICAR POR i UNA Y OTRA VEZ ===")
w = 1 + 0j
for paso in range(1, 5):
    w = w * 1j
    print(f"Paso {paso}: {w.real + 0.0:+.0f} {w.imag + 0.0:+.0f}i  -> ángulo {math.degrees(cmath.phase(w)) % 360:.0f} grados")

# =============================================
# 3. EULER: e^(i·ángulo) gira lo que quieras
# =============================================
print("\n=== GIRAR 3 + 4i 30 GRADOS ===")
giro = cmath.exp(1j * math.radians(30))
z_girado = z * giro
print(f"Antes:   ángulo {math.degrees(cmath.phase(z)):.1f} | longitud {abs(z):.1f}")
print(f"Después: ángulo {math.degrees(cmath.phase(z_girado)):.1f} | longitud {abs(z_girado):.1f}")

# =============================================
# 4. RoPE: cómo sabe un LLM a qué distancia están dos palabras
# =============================================
q = 1.0 + 2.0j      # "pregunta" de una palabra
k = 2.0 - 0.5j      # "clave" de otra palabra
theta = 0.3         # cuánto se gira por cada posición

def girar(v, posicion):
    return v * cmath.exp(1j * theta * posicion)

def similitud(a, b):
    """Producto punto de las dos flechas (parte real de a · conj(b))."""
    return (a * b.conjugate()).real

print("\n=== RoPE: GIRAR CADA PALABRA SEGÚN SU POSICIÓN ===")
for pos_q, pos_k in [(2, 5), (10, 13), (100, 103), (2, 9)]:
    s = similitud(girar(q, pos_q), girar(k, pos_k))
    print(f"Palabras en posiciones {pos_q:>3} y {pos_k:>3} (distancia {pos_k - pos_q}): similitud {s:+.4f}")
import numpy as np

personas = ["Ana", "Bea", "Carlos", "Dani", "Eva", "Fran", "Gema", "Hugo"]
amistades = [("Ana", "Bea"), ("Ana", "Carlos"), ("Bea", "Carlos"), ("Bea", "Dani"),
             ("Carlos", "Dani"), ("Dani", "Eva"), ("Eva", "Fran"), ("Eva", "Gema"),
             ("Fran", "Hugo"), ("Gema", "Hugo")]
idx = {p: i for i, p in enumerate(personas)}

def matriz(amistades):
    A = np.zeros((8, 8))
    for a, b in amistades:
        A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1
    return A

def laplaciano(A):
    """L = D - A  (D = diagonal con el grado de cada uno)"""
    return np.diag(A.sum(axis=1)) - A

# =============================================
# 1. AUTOVALORES DEL LAPLACIANO: ¿cuántos trozos tiene la red?
# =============================================
print("=== ¿CUÁNTOS GRUPOS SEPARADOS HAY? ===")
A = matriz(amistades)
A_cortada = matriz([e for e in amistades if e != ("Dani", "Eva")])   # se pelean Dani y Eva
for nombre, M in [("Red completa", A), ("Sin la amistad Dani-Eva", A_cortada)]:
    valores = np.linalg.eigvalsh(laplaciano(M))
    ceros = np.sum(np.abs(valores) < 1e-9)
    print(f"{nombre:>24}: autovalores {np.round(valores, 2) + 0.0} -> {ceros} cero(s)")

# =============================================
# 2. AGRUPAMIENTO ESPECTRAL: partir la red en dos con el vector de Fiedler
# =============================================
valores, vectores = np.linalg.eigh(laplaciano(A))
fiedler = vectores[:, 1]                       # el del 2.º autovalor más pequeño
if fiedler[idx["Ana"]] > 0:                    # (el signo es arbitrario: lo fijamos)
    fiedler = -fiedler
print("\n=== VECTOR DE FIEDLER (su signo dice el grupo) ===")
for p in personas:
    v = fiedler[idx[p]]
    print(f"{p:>7}: {v:+.2f}  -> grupo {'A' if v < 0 else 'B'}")

# =============================================
# 3. PASO DE MENSAJES (así "piensa" una red neuronal de grafos)
# =============================================
# A Ana le encanta el fútbol (1); al resto, de momento, nada (0).
# En cada ronda, cada persona se queda con la MEDIA de ella misma y sus amigos.
gusto = np.zeros(8)
gusto[idx["Ana"]] = 1.0
A_con_yo = A + np.eye(8)                       # cada uno también se escucha a sí mismo
media = A_con_yo / A_con_yo.sum(axis=1, keepdims=True)

print("\n=== EL GUSTO DE ANA SE PROPAGA POR LA RED ===")
print("ronda  " + " ".join(f"{p[:4]:>5}" for p in personas))
print(f"{0:>5}  " + " ".join(f"{v:5.2f}" for v in gusto))
for ronda in range(1, 6):
    gusto = media @ gusto
    print(f"{ronda:>5}  " + " ".join(f"{v:5.2f}" for v in gusto))
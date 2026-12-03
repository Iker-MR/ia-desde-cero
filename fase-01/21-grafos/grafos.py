import numpy as np
from collections import deque

# =============================================
# 1. UNA RED DE AMIGOS
# =============================================
personas = ["Ana", "Bea", "Carlos", "Dani", "Eva", "Fran", "Gema", "Hugo"]
amistades = [("Ana", "Bea"), ("Ana", "Carlos"), ("Bea", "Carlos"), ("Bea", "Dani"),
             ("Carlos", "Dani"), ("Dani", "Eva"), ("Eva", "Fran"), ("Eva", "Gema"),
             ("Fran", "Hugo"), ("Gema", "Hugo")]

# Lista de vecinos: para cada persona, sus amigos
vecinos = {p: [] for p in personas}
for a, b in amistades:
    vecinos[a].append(b)
    vecinos[b].append(a)

# Matriz de adyacencia: 1 si son amigos, 0 si no
idx = {p: i for i, p in enumerate(personas)}
A = np.zeros((8, 8), dtype=int)
for a, b in amistades:
    A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1

print("=== MATRIZ DE ADYACENCIA ===")
print("        " + " ".join(f"{p[:3]:>3}" for p in personas))
for p in personas:
    print(f"{p:>7} " + " ".join(f"{v:>3}" for v in A[idx[p]]))

# =============================================
# 2. GRADO: ¿quién tiene más amigos?
# =============================================
grado = A.sum(axis=1)
print("\n=== GRADO (número de amigos) ===")
for p in personas:
    print(f"{p:>7}: {grado[idx[p]]}  {'●' * grado[idx[p]]}")

# =============================================
# 3. BFS: el camino MÁS CORTO (por capas, como una onda en el agua)
# =============================================
def bfs(inicio, fin):
    cola = deque([[inicio]])
    visto = {inicio}
    while cola:
        camino = cola.popleft()
        if camino[-1] == fin:
            return camino
        for v in vecinos[camino[-1]]:
            if v not in visto:
                visto.add(v)
                cola.append(camino + [v])

# =============================================
# 4. DFS: tirar por un camino hasta el fondo antes de probar otro
# =============================================
def dfs(actual, fin, visto=None):
    visto = visto or {actual}
    if actual == fin:
        return [actual]
    for v in vecinos[actual]:
        if v not in visto:
            visto.add(v)
            resto = dfs(v, fin, visto)
            if resto:
                return [actual] + resto

print("\n=== DE ANA A HUGO ===")
c_bfs, c_dfs = bfs("Ana", "Hugo"), dfs("Ana", "Hugo")
print(f"BFS: {' -> '.join(c_bfs)}  ({len(c_bfs) - 1} pasos)")
print(f"DFS: {' -> '.join(c_dfs)}  ({len(c_dfs) - 1} pasos)")

# =============================================
# 5. A @ A: ¿cuántos amigos en común?
# =============================================
A2 = A @ A
print("\n=== A @ A: AMIGOS EN COMÚN ===")
for a, b in [("Ana", "Dani"), ("Eva", "Hugo"), ("Ana", "Hugo")]:
    print(f"{a} y {b}: {A2[idx[a], idx[b]]} amigos en común")
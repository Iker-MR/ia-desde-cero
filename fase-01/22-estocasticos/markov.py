import numpy as np

rng = np.random.default_rng(0)

# =============================================
# 1. EL PASEO ALEATORIO (el paseo del borracho)
# =============================================
print("=== 10.000 PASEANTES: CADA PASO, +1 o -1 AL AZAR ===")
for pasos in [100, 400]:
    finales = rng.choice([-1, 1], size=(10_000, pasos)).sum(axis=1)
    print(f"{pasos:>4} pasos: posición media {finales.mean():+.2f} | distancia típica {np.sqrt(np.mean(finales**2)):.1f}")

# =============================================
# 2. CADENA DE MARKOV: el tiempo de mañana solo depende del de hoy
# =============================================
estados = ["sol", "nubes", "lluvia"]
#               mañana:  sol   nubes  lluvia
P = np.array([[0.7, 0.2, 0.1],     # hoy sol
              [0.3, 0.4, 0.3],     # hoy nubes
              [0.2, 0.4, 0.4]])    # hoy lluvia

print("\n=== PROBABILIDAD DEL TIEMPO DENTRO DE N DÍAS ===")
for inicio in ["sol", "lluvia"]:
    print(f"Si hoy hay {inicio}:")
    dist = np.zeros(3)
    dist[estados.index(inicio)] = 1.0
    for dia in range(1, 21):
        dist = dist @ P                      # un día más
        if dia in (1, 2, 5, 20):
            texto = " | ".join(f"{e} {p:.0%}" for e, p in zip(estados, dist))
            print(f"   día {dia:>2}: {texto}")

# La distribución que ya no cambia (estacionaria) = vector propio con autovalor 1
valores, vectores = np.linalg.eig(P.T)
estacionaria = np.real(vectores[:, np.argmin(np.abs(valores - 1))])
estacionaria = estacionaria / estacionaria.sum()
print("Estacionaria (autovalor 1): " + " | ".join(f"{e} {p:.0%}" for e, p in zip(estados, estacionaria)))

# =============================================
# 3. UN GENERADOR DE TEXTO DE MARKOV (un "LLM" de juguete)
# =============================================
texto = ("el gato come pescado . el perro come carne . "
         "el gato duerme en el sofa . el perro duerme en la calle .").split()

siguientes = {}
for actual, sig in zip(texto, texto[1:]):
    siguientes.setdefault(actual, []).append(sig)

print("\n=== ¿QUÉ PALABRA PUEDE VENIR DESPUÉS? ===")
for palabra in ["el", "come", "duerme", "en"]:
    print(f"'{palabra}' -> {siguientes[palabra]}")

print("\n=== FRASES GENERADAS (cada palabra solo mira la anterior) ===")
frases_originales = {"el gato come pescado", "el perro come carne",
                     "el gato duerme en el sofa", "el perro duerme en la calle"}
for _ in range(6):
    palabra, frase = "el", ["el"]
    while palabra != ".":
        palabra = rng.choice(siguientes[palabra])
        frase.append(palabra)
    nueva = " ".join(frase[:-1])
    print(f"{nueva:<35} {'(estaba en el texto)' if nueva in frases_originales else '<- ¡NUEVA!'}")
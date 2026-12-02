import numpy as np

rng = np.random.default_rng(0)

# =============================================
# 1. UNA SEÑAL = MEZCLA DE ONDAS (1 segundo, 200 medidas)
# =============================================
n = 200
t = np.arange(n) / n                                   # de 0 a 1 segundo
limpia = 1.0 * np.sin(2 * np.pi * 3 * t) + 0.5 * np.sin(2 * np.pi * 10 * t)
ruido = rng.normal(0, 0.6, n)
senal = limpia + ruido

# =============================================
# 2. FOURIER: ¿qué ondas lleva dentro la mezcla?
# =============================================
espectro = np.fft.rfft(senal)                          # la "receta" de la señal
frecuencias = np.fft.rfftfreq(n, d=1 / n)              # 0, 1, 2, ... ondas por segundo
fuerza = np.abs(espectro) / (n / 2)

print("=== LAS 4 ONDAS MÁS FUERTES QUE ENCUENTRA FOURIER ===")
for i in np.argsort(fuerza)[::-1][:4]:
    print(f"{frecuencias[i]:>4.0f} ondas por segundo -> fuerza {fuerza[i]:.2f}  {'█' * int(fuerza[i] * 30)}")

# =============================================
# 3. FILTRAR EL RUIDO: quitar las ondas rápidas y volver a juntar
# =============================================
filtrado = espectro.copy()
filtrado[frecuencias > 15] = 0                         # fuera todo lo de más de 15
recuperada = np.fft.irfft(filtrado, n)

print("\n=== ¿CUÁNTO SE PARECE A LA SEÑAL LIMPIA? (error medio) ===")
print(f"Señal con ruido: {np.mean(np.abs(senal - limpia)):.3f}")
print(f"Tras el filtro:  {np.mean(np.abs(recuperada - limpia)):.3f}")

# =============================================
# 4. VELOCIDAD: FFT frente a hacerlo a mano
# =============================================
def fourier_a_mano(x):
    N = len(x)
    k = np.arange(N)
    return np.array([np.sum(x * np.exp(-2j * np.pi * f * k / N)) for f in range(N)])

print("\n=== ¿LA FFT DA LO MISMO QUE LA FÓRMULA A MANO? ===")
print(f"Diferencia máxima: {np.max(np.abs(fourier_a_mano(senal)[: n // 2 + 1] - espectro)):.1e}")
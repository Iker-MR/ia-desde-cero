import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

rng = np.random.default_rng(11)

# =============================================
# 1. LA CURVA ROC A MANO: un detector de fraude da una PUNTUACIÓN (0 a 1)
#    1.000 transacciones, 10 % fraudes
# =============================================
y = np.array([1] * 100 + [0] * 900)
puntuacion = np.where(y == 1, rng.beta(5, 2, 1000), rng.beta(2, 5, 1000))   # los fraudes puntúan más alto (casi siempre)

print("=== MOVER EL UMBRAL: ¿cuántos fraudes pillo y cuántas falsas alarmas? ===")
for umbral in [0.9, 0.7, 0.5, 0.3, 0.1]:
    alarma = puntuacion >= umbral
    pillados = alarma[y == 1].mean()                 # exhaustividad (de la 2.03)
    falsas = alarma[y == 0].mean()                   # % de clientes honrados molestados
    print(f"umbral {umbral}: pillo {pillados:4.0%} de los fraudes | molesto al {falsas:4.0%} de los honrados")

# AUC a mano: si cojo un fraude y un honrado al azar, ¿qué probabilidad hay de que el fraude puntúe más?
fraudes, honrados = puntuacion[y == 1], puntuacion[y == 0]
auc_mano = np.mean(fraudes[:, None] > honrados[None, :])
print(f"\nAUC a mano: {auc_mano:.3f} | AUC de sklearn: {roc_auc_score(y, puntuacion):.3f}")
print(f"AUC de un modelo que puntúa AL AZAR: {roc_auc_score(y, rng.uniform(0, 1, 1000)):.2f}")

# =============================================
# 2. CUANDO EL FRAUDE ES MUY RARO: 1 % de fraudes
# =============================================
y2 = np.array([1] * 100 + [0] * 9900)
p2 = np.where(y2 == 1, rng.beta(5, 2, 10000), rng.beta(2, 5, 10000))
umbral = np.quantile(p2[y2 == 1], 0.20)              # umbral que pilla el 80 % de los fraudes
alarma = p2 >= umbral
print("\n=== MISMO DETECTOR, PERO SOLO 1 % DE FRAUDES ===")
print(f"AUC: {roc_auc_score(y2, p2):.2f}  (¡parece buenísimo!)")
print(f"para pillar el 80 % de los fraudes salta la alarma {alarma.sum()} veces: "
      f"{alarma[y2 == 1].sum()} fraudes y {alarma[y2 == 0].sum()} honrados")
print(f"precisión: {y2[alarma].mean():.0%} de las alarmas son fraude de verdad")
print(f"PR-AUC (average precision): {average_precision_score(y2, p2):.2f}")

# =============================================
# 3. MÉTRICAS DE REGRESIÓN: precio de 10 pisos (errores en miles de €)
# =============================================
real = np.array([150, 210, 180, 320, 260, 190, 400, 230, 170, 280])
modelo_a = real + np.array([20, -20, 20, -20, 20, -20, 20, -20, 20, -20])   # falla un poco en todos
modelo_b = real + np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 200])               # clava 9 y falla mucho en 1
def metricas(pred):
    e = pred - real
    mae = np.mean(np.abs(e))
    rmse = np.sqrt(np.mean(e ** 2))
    r2 = 1 - np.sum(e ** 2) / np.sum((real - real.mean()) ** 2)
    return f"MAE {mae:5.1f} mil € | RMSE {rmse:5.1f} mil € | R² {r2:.2f}"
print("\n=== DOS MODELOS DE PRECIOS DE PISOS ===")
print(f"A (falla 20 mil en todos):         {metricas(modelo_a)}")
print(f"B (clava 9, falla 200 mil en uno): {metricas(modelo_b)}")
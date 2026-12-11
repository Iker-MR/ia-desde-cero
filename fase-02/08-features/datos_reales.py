import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(9)

# =============================================
# 1. DATOS QUE FALTAN: clientes que no dicen su sueldo
#    ¿Quién no paga el préstamo? (impago = 1)
# =============================================
def clientes(n):
    sueldo = rng.uniform(15, 90, n)                       # miles de €
    deuda = rng.uniform(0, 40, n)                         # miles de € al año
    impago = (deuda / sueldo > 0.4).astype(int)
    # los que NO van a pagar esconden su sueldo más a menudo (40 % frente a 10 %)
    esconde = rng.uniform(0, 1, n) < np.where(impago == 1, 0.4, 0.1)
    sueldo = np.where(esconde, np.nan, sueldo)
    return sueldo, deuda, impago

s_tr, d_tr, y_tr = clientes(1000)
s_te, d_te, y_te = clientes(3000)
print("=== DATOS QUE FALTAN ===")
print(f"clientes sin sueldo: {np.isnan(s_tr).mean():.0%} de los de train")

def modelo(cols_tr, cols_te):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=100, max_iter=1000)).fit(cols_tr, y_tr)
    acierta = m.predict(cols_te) == y_te
    sin_sueldo = np.isnan(s_te)
    return f"test {acierta.mean():.0%} | con los que NO dicen el sueldo: {acierta[sin_sueldo].mean():.0%}"

ok_tr, ok_te = ~np.isnan(s_tr), ~np.isnan(s_te)
m_a = make_pipeline(StandardScaler(), LogisticRegression(C=100, max_iter=1000))
m_a.fit(np.column_stack([s_tr, d_tr])[ok_tr], y_tr[ok_tr])
print(f"A) borrar las filas sin sueldo:   test {m_a.score(np.column_stack([s_te, d_te])[ok_te], y_te[ok_te]):.0%}"
      f" | pero NO sabe responder al {1 - ok_te.mean():.0%} de los clientes")
media = np.nanmean(s_tr)
rellena = lambda s: np.where(np.isnan(s), media, s)
falta = lambda s: np.isnan(s).astype(int)
print(f"B) rellenar con la media:         {modelo(np.column_stack([rellena(s_tr), d_tr]), np.column_stack([rellena(s_te), d_te]))}")
print(f"C) media + columna 'faltaba':     {modelo(np.column_stack([rellena(s_tr), d_tr, falta(s_tr)]), np.column_stack([rellena(s_te), d_te, falta(s_te)]))}")

# =============================================
# 2. TEXTO A NÚMEROS: bolsa de palabras con reseñas de restaurantes
# =============================================
buenas = ["riquísimo", "excelente", "volveremos", "amable", "recomendable", "delicioso"]
malas = ["frío", "lento", "caro", "horrible", "sucio", "decepcionante"]
neutras = ["comida", "servicio", "local", "camarero", "plato", "precio", "muy", "el", "la", "bastante"]
def resenas(n):
    textos, y = [], []
    for _ in range(n):
        positiva = rng.uniform() < 0.5
        lista = buenas if positiva else malas
        palabras = list(rng.choice(lista, 2)) + list(rng.choice(neutras, 4))
        if rng.uniform() < 0.15:                          # a veces se cuela una palabra del otro lado
            palabras.append(rng.choice(malas if positiva else buenas))
        rng.shuffle(palabras)
        textos.append(" ".join(palabras)); y.append(int(positiva))
    return textos, np.array(y)

t_tr, r_tr = resenas(400)
t_te, r_te = resenas(1000)
bolsa = CountVectorizer().fit(t_tr)                       # aprende el vocabulario
print("\n=== TEXTO: BOLSA DE PALABRAS ===")
print(f"reseña: '{t_tr[0]}'")
v = bolsa.transform([t_tr[0]]).toarray()[0]
print("como números:", {p: int(v[i]) for p, i in sorted(bolsa.vocabulary_.items()) if v[i] > 0})
print(f"vocabulario: {len(bolsa.vocabulary_)} palabras -> cada reseña es un vector de {len(bolsa.vocabulary_)} números")
clf = LogisticRegression().fit(bolsa.transform(t_tr), r_tr)
print(f"regresión logística: test {clf.score(bolsa.transform(t_te), r_te):.0%}")
pesos = sorted(zip(clf.coef_[0], bolsa.get_feature_names_out()))
print("palabras más negativas:", [p for _, p in pesos[:3]])
print("palabras más positivas:", [p for _, p in pesos[-3:]])
print("palabras más neutras:  ", [p for _, p in sorted(pesos, key=lambda t: abs(t[0]))[:3]])
f1, f2 = "el plato excelente el servicio lento", "el plato lento el servicio excelente"
v1, v2 = bolsa.transform([f1, f2]).toarray()
print(f"'{f1}' vs '{f2}': ¿mismo vector? {np.array_equal(v1, v2)}")

# =============================================
# 3. LA TRAMPA: data leakage (una columna "del futuro")
#    Al pedir el préstamo sabemos sueldo y deuda.
#    'llamadas_de_recobro' solo existe DESPUÉS de dejar de pagar.
# =============================================
def solicitudes(n):
    sueldo = rng.uniform(15, 90, n)
    deuda = rng.uniform(0, 40, n)
    impago = ((deuda / sueldo + rng.normal(0, 0.12, n)) > 0.4).astype(int)
    recobro = np.where(impago == 1, rng.integers(1, 8, n), 0)
    return np.column_stack([sueldo, deuda, recobro]), impago

X_tr, y_tr = solicitudes(1000)
X_te, y_te = solicitudes(3000)
print("\n=== DATA LEAKAGE ===")
rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_tr, y_tr)
print(f"con 'llamadas_de_recobro': test {rf.score(X_te, y_te):.0%}")
print("importancias:", {n: f"{i:.0%}" for n, i in zip(["sueldo", "deuda", "recobro"], rf.feature_importances_)})
X_real = X_te.copy(); X_real[:, 2] = 0                    # el día de la solicitud nadie tiene llamadas aún
print(f"EN PRODUCCIÓN (recobro = 0 para todos): {rf.score(X_real, y_te):.0%} | dice 'impago' al {rf.predict(X_real).mean():.0%}")
rf2 = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_tr[:, :2], y_tr)
print(f"modelo honesto (sueldo y deuda):   test {rf2.score(X_te[:, :2], y_te):.0%}")
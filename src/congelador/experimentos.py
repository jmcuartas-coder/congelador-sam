"""Experimentos de Monte Carlo con el gemelo completo (enunciado, pasos 5 y 6).

Una "corrida" = N trayectorias de 12 h generadas con UNA semilla:
  1. se sortean parámetros del proceso, aperturas, sensores y calibración;
  2. se simula el proceso (verdad);
  3. se miden RTD, NTC y pared con calibración, y se reconstruyen temperaturas.

Escenarios (cambian solo el proceso; todo lo aleatorio es idéntico entre ellos):
  nominal : sello nominal
  fuga_x2 : conductancia de fuga Gs duplicada
  falla   : sello nominal + refrigeración anulada de la hora 4 a la 6
"""
import numpy as np

from . import parametros as P
from . import sensores as S
from . import calibracion as C
from .aleatorio import generadores
from .puerta import aperturas_aleatorias
from .simulador import simular

H = 3600.0
ESCENARIOS = ("nominal", "fuga_x2", "falla")
FALLA = (4 * H, 6 * H)
ESTABLE_TRAS_CIERRE = 600.0      # "operación estable": puerta cerrada hace ≥ 10 min


def muestrear_planta(rng, n):
    """Capacidades y conductancias ±10 % (uniforme), ambiente U[23, 27] °C. Una vez por trayectoria."""
    p = {k: v * (1 + rng.uniform(-0.1, 0.1, n)) for k, v in P.NOMINAL.items()}
    Te = rng.uniform(23.0, 27.0, n)
    return p, Te


def corrida(semilla, n, escenario="nominal"):
    """Simula y mide n trayectorias. Devuelve un dict con verdad, mediciones y metadatos."""
    g = generadores(semilla)
    p, Te = muestrear_planta(g["parametros"], n)
    puertas = [aperturas_aleatorias(g["puerta"], P.HORIZONTE_H * H) for _ in range(n)]
    s = S.muestrear_sensores(g["sensores"], n)
    cal = C.calibrar(C.medir_banos(s, g["calibracion"], C.BANOS_CAL))

    if escenario == "fuga_x2":
        p = dict(p); p["Gs"] = 2 * p["Gs"]          # mismos sorteos, solo se duplica Gs
    falla = FALLA if escenario == "falla" else None

    r = simular(p=p, Te=Te, puertas=puertas, falla=falla)
    X = r["x"]                                       # (n, K, 3) verdad
    K = X.shape[1]
    med = {}
    for c, j in (("rtd", 0), ("ntc", 0), ("pared", 2)):
        ruido = g["ruido_" + c].normal(0, S.SIGMA[c], (n, K))
        med[c] = C.aplicar(cal, S.leer(X[:, :, j], c, s, ruido), c)
    return dict(t=r["t"], x=X, qc=r["qc"], d=r["d"], med=med, puertas=puertas,
                escenario=escenario, semilla=semilla)


# -----------------------------------------------------------------------------
# Condiciones de operación por muestra
# -----------------------------------------------------------------------------
def condiciones(res):
    """Máscaras (n, K): estable / puerta (abierta o < 10 min tras cerrar) / falla y recuperación."""
    t = res["t"]
    n, K = res["d"].shape
    desde_cierre = np.full((n, K), np.inf)
    for j, ev in enumerate(res["puertas"]):
        for a, c in ev:
            m = t >= a
            desde_cierre[j, m] = np.minimum(desde_cierre[j, m], np.where(t[m] < c, 0.0, t[m] - c))
    puerta = desde_cierre < ESTABLE_TRAS_CIERRE
    falla = np.zeros((n, K), bool)
    if res["escenario"] == "falla":
        # falla + recuperación: hasta que el aire vuelve a la banda (Ta <= -24 °C) tras la hora 6
        ta = res["x"][:, :, 0]
        for j in range(n):
            k0, k6 = np.searchsorted(t, FALLA[0]), np.searchsorted(t, FALLA[1])
            vuelve = np.nonzero(ta[j, k6:] <= P.T_ON)[0]
            k_fin = k6 + (vuelve[0] if vuelve.size else K)
            falla[j, k0:k_fin] = True
    estable = ~puerta & ~falla
    return dict(estable=estable, puerta=puerta & ~falla, falla=falla)


# -----------------------------------------------------------------------------
# Variantes de medición del aire (la "mejora" se elige con la semilla de desarrollo)
# -----------------------------------------------------------------------------
def u_calibrado(canal):
    """Incertidumbre estándar calibrada de un canal (de la fase 4, propagación lineal)."""
    from .incertidumbre import propagacion_lineal
    return propagacion_lineal(canal, True)["u"]


def variantes_aire(res):
    """Devuelve {nombre: (estimación de Ta (n, K), incertidumbre estándar u)}."""
    ur, un = u_calibrado("rtd"), u_calibrado("ntc")
    rtd, ntc = res["med"]["rtd"], res["med"]["ntc"]
    out = {"RTD": (rtd, ur), "NTC": (ntc, un)}
    # Fusión por inverso de varianza: ambos miden la MISMA magnitud (Ta) en el mismo instante
    w_r, w_n = 1 / ur**2, 1 / un**2
    out["Fusión RTD+NTC"] = ((w_r * rtd + w_n * ntc) / (w_r + w_n), 1 / np.sqrt(w_r + w_n))
    # Promedio móvil causal de m muestras de la RTD: reduce ruido, pero introduce retraso
    u_fija = np.sqrt(ur**2 - S.SIGMA["rtd"]**2)          # parte no aleatoria por muestra
    for m in (3, 6):
        ker = np.ones(m) / m
        pm = np.apply_along_axis(lambda z: np.convolve(z, ker, "full")[:z.size], 1, rtd)
        pm[:, :m - 1] = rtd[:, :m - 1]                    # arranque sin ventana completa
        out[f"RTD prom. {m} muestras"] = (pm, np.hypot(u_fija, S.SIGMA["rtd"] / np.sqrt(m)))
    return out


def metricas(est, verdad, u, mascara):
    """Sesgo, RMSE, semiancho del intervalo 95 % (1.96 u) y cobertura sobre las muestras de la máscara."""
    e = (est - verdad)[mascara]
    U = 1.96 * u
    return dict(sesgo=e.mean(), rmse=np.sqrt((e**2).mean()), semiancho=U,
                cobertura=np.mean(np.abs(e) <= U), n=e.size)


# -----------------------------------------------------------------------------
# Producto: excursiones y recuperación
# -----------------------------------------------------------------------------
def excursiones(res):
    """Por trayectoria: ¿salió Tp de [-50, -15]?, tiempo fuera [s], máximo de Tp y, con falla,
    recuperación: rec_aire = tiempo tras la hora 6 hasta que Ta vuelve a la banda (≤ -24 °C)."""
    t, tp, ta = res["t"], res["x"][:, :, 1], res["x"][:, :, 0]
    dt = t[1] - t[0]
    lo, hi = P.RANGO_PRODUCTO
    fuera = (tp < lo) | (tp > hi)
    out = dict(salio=fuera.any(1), t_fuera=fuera.sum(1) * dt, tp_max=tp.max(1))
    if res["escenario"] == "falla":
        k6 = np.searchsorted(t, FALLA[1]); k4 = np.searchsorted(t, FALLA[0])
        rec = np.array([np.argmax(ta[j, k6:] <= P.T_ON) * dt if (ta[j, k6:] <= P.T_ON).any()
                        else np.inf for j in range(ta.shape[0])])
        tp_ini = tp[:, k4]
        # Producto: el aire vuelve rápido, pero Tp regresa con τ de horas. Se reporta
        # cuánto subió durante la falla, su pico y cuánto le falta al final del horizonte.
        out.update(rec_aire=rec, ta_max_falla=ta[:, k4:k6 + 1].max(1),
                   dtp_falla=tp[:, k6:].max(1) - tp_ini,
                   t_pico_tp=(np.argmax(tp[:, k6:], axis=1)) * dt,
                   dtp_residual_12h=tp[:, -1] - tp_ini)
    return out


def error_mc_proporcion(p, n):
    """Error estándar de una probabilidad estimada; con 0 eventos, cota superior 95 % ≈ 3/n."""
    return np.sqrt(p * (1 - p) / n) if p > 0 else 3.0 / n


def percentil_bootstrap(x, q, rng, b=500):
    """Percentil q de x y su error estándar por bootstrap."""
    est = np.percentile(x, q)
    bs = [np.percentile(rng.choice(x, x.size), q) for _ in range(b)]
    return est, np.std(bs)

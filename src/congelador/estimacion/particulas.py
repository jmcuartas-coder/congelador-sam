"""Filtro de partículas bootstrap (enunciado, parte C).

Mismo modelo (F, B_Delta), misma Q, misma R, mismo x0/P0 y mismas mediciones que el KF.

1. Sortear N estados iniciales ~ N(x0, P0); pesos 1/N.
2. Propagar cada partícula: x_i = F x_i + B_Delta u + w_i,  w_i ~ N(0, Q).
3. Pesos con log-verosimilitud gaussiana: log w_i += -1/2 (z - H x_i)^T R^-1 (z - H x_i);
   se resta el máximo antes de exponenciar y normalizar (evita subdesbordamiento).
   N_eff = 1 / sum(w_i^2).
4. Media y percentiles ponderados de Tp ANTES de remuestrear.
   Remuestreo sistemático si N_eff < N/2 y pesos a 1/N.
   Sin mediciones: solo propagar y conservar pesos.

Empobrecimiento en Tp (hallazgo de la Parte C): los pesos casi no dependen de Tp y se
remuestrea en ~70 % de los pasos; como Q_pp es diminuta, la nube de Tp pierde diversidad
por deriva genealógica y colapsa en pocas horas. `regularizar=True` repone la pérdida esperada de
covarianza tras cada remuestreo (Sig/N_eff); se evaluó y NO evita el colapso.

Verosimilitudes todas prácticamente nulas (todas las partículas a más de ~10 sigma de la
medición): restar el máximo evita el NaN, pero el peso quedaría concentrado en una sola
partícula por puro azar numérico. En ese caso se registra una falla numérica, NO se
actualizan los pesos (la medición se trata como no informativa, igual que un dato ausente)
y la nube se ensancha con el ruido de proceso en los pasos siguientes.
"""
import time

import numpy as np

from . import config as C
from .kalman import matrices_por_modo

UMBRAL_D2 = 100.0     # distancia de Mahalanobis^2 mínima a partir de la cual se declara colapso


def percentil_ponderado(valores, pesos, qs):
    orden = np.argsort(valores)
    v, w = valores[orden], pesos[orden]
    cdf = np.cumsum(w) - 0.5 * w                 # punto medio de cada masa
    return np.interp(qs, cdf, v)


def remuestreo_sistematico(pesos, rng):
    """Un solo número aleatorio y N posiciones equiespaciadas: menor varianza que el multinomial."""
    n = len(pesos)
    pos = (rng.random() + np.arange(n)) / n
    idx = np.searchsorted(np.cumsum(pesos), pos)
    return np.minimum(idx, n - 1)


def filtrar(med, N=1000, Q=None, R=C.R, semilla=0, modos=None, regularizar=False):
    """Corre el PF. Devuelve medias, percentiles de Tp, N_eff, remuestreos, fallas y costo."""
    Q = C.Q() if Q is None else Q
    modos = matrices_por_modo() if modos is None else modos
    rng = np.random.default_rng(semilla)
    z, u, puerta = med["z"], med["u"], med["puerta"]
    n = len(z)
    Lq = np.linalg.cholesky(Q)

    x0, P0 = C.estado_inicial(z[0])
    X = x0 + rng.standard_normal((N, 3)) @ np.linalg.cholesky(P0).T     # paso 1
    w = np.full(N, 1.0 / N)

    media = np.zeros((n, 3)); p_tp = np.zeros((n, 2)); neff = np.zeros(n)
    remuestreo = np.zeros(n, bool); falla = np.zeros(n, bool); sd_tp = np.zeros(n)
    t0 = time.perf_counter()
    for k in range(n):
        if k > 0:                                                         # paso 2
            d = 0 if np.isnan(puerta[k - 1]) else int(puerta[k - 1])
            F, Bd = modos[d]
            X = X @ F.T + Bd @ u[k - 1] + rng.standard_normal((N, 3)) @ Lq.T
        ok = ~np.isnan(z[k])
        if ok.any():                                                      # paso 3
            E = z[k][ok] - X @ C.H[ok].T                                  # (N, m) innovaciones
            Rinv = np.linalg.inv(R[np.ix_(ok, ok)])                       # diagonal 3x3: trivial
            d2 = np.einsum("ij,jk,ik->i", E, Rinv, E)
            if d2.min() > UMBRAL_D2:
                falla[k] = True                                           # no informativa
            else:
                logw = np.log(w) - 0.5 * d2
                logw -= logw.max()
                w = np.exp(logw); w /= w.sum()
        neff[k] = 1.0 / np.sum(w ** 2)
        media[k] = w @ X                                                  # paso 4 (antes de remuestrear)
        p_tp[k] = percentil_ponderado(X[:, 1], w, [0.025, 0.975])
        sd_tp[k] = np.sqrt(w @ (X[:, 1] - media[k, 1]) ** 2)
        if ok.any() and neff[k] < N / 2:
            mu = media[k]
            Sig = (X - mu).T @ ((X - mu) * w[:, None])                    # covarianza ponderada
            X = X[remuestreo_sistematico(w, rng)]
            w = np.full(N, 1.0 / N); remuestreo[k] = True
            if regularizar:
                # El remuestreo reduce en promedio la covarianza de la nube en un factor (1 - 1/N_eff).
                # Con remuestreo casi en cada paso y Q_pp diminuta, Tp colapsa (empobrecimiento).
                # Se repone exactamente esa pérdida esperada con ruido de covarianza Sig/N_eff.
                L = np.linalg.cholesky(Sig / neff[k] + 1e-14 * np.eye(3))
                X = X + rng.standard_normal((N, 3)) @ L.T
    costo = (time.perf_counter() - t0) / n
    return dict(sd_tp=sd_tp, x=media, p_tp=p_tp, neff=neff, remuestreo=remuestreo, falla=falla,
                costo_s=costo, N=N, t=med["t"])


def intervalo_tp(res_pf, sigma_sesgo_tp):
    """Intervalo del 95 % de Tp: percentiles de las partículas combinados con el sesgo fijo.

    sigma_sesgo_tp (K,) es la desviación de Tp por sesgo de sensores; se toma de la
    sensibilidad lineal del modelo (kalman.intervalo_tp), que es la misma para ambos filtros.
    Se combina en cuadratura a cada lado de la media.
    """
    m = res_pf["x"][:, 1]
    lo = m - np.sqrt((m - res_pf["p_tp"][:, 0]) ** 2 + (1.96 * sigma_sesgo_tp) ** 2)
    hi = m + np.sqrt((res_pf["p_tp"][:, 1] - m) ** 2 + (1.96 * sigma_sesgo_tp) ** 2)
    return m, lo, hi

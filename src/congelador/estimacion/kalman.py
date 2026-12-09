"""Filtro de Kalman lineal (enunciado, parte B).

Predicción:     x- = F x+ + B_Delta u            P- = F P+ F^T + Q
Innovación:     e  = z - H x-                    S  = H P- H^T + R
Ganancia:       K  = P- H^T S^-1   (se resuelve S K^T = H P-, sin invertir S)
Actualización:  x+ = x- + K e
                P+ = (I - K H) P- (I - K H)^T + K R K^T     (forma de Joseph)

Canales ausentes (NaN): se omiten sus filas de H, z y R.  Si faltan todos: solo predicción.
Puerta: si el registro la informa se usa F(d); si está oculta se usa el modo cerrado (d = 0).
El filtro solo recibe lo que devuelve datos.leer_mediciones (nunca la verdad).
"""
import numpy as np

from . import config as C
from .modelo_discreto import discretizar


def matrices_por_modo(p=C.P_NOM, dt=C.DT):
    """F y B_Delta precalculadas para puerta cerrada (0) y abierta (1)."""
    return {d: discretizar(d, p, dt) for d in (0, 1)}


def predecir(x, P, F, Bd, u, Q):
    return F @ x + Bd @ u, F @ P @ F.T + Q


def actualizar(x, P, z, H=C.H, R=C.R):
    """Actualización con los canales disponibles. Devuelve x+, P+, e, S, K (3x3) y canales usados."""
    ok = ~np.isnan(z)
    K_full = np.zeros((3, len(z)))
    if not ok.any():                                    # sin mediciones: solo predicción
        return x, P, None, None, K_full, ok
    Hk, Rk, zk = H[ok], R[np.ix_(ok, ok)], z[ok]
    e = zk - Hk @ x
    S = Hk @ P @ Hk.T + Rk
    K = np.linalg.solve(S, Hk @ P).T                    # K = P H^T S^-1, sin inv(S)
    I_KH = np.eye(len(x)) - K @ Hk
    P_new = I_KH @ P @ I_KH.T + K @ Rk @ K.T            # Joseph: simétrica y definida positiva
    K_full[:, ok] = K
    return x + K @ e, P_new, e, S, K_full, ok


def filtrar(med, Q=None, R=C.R, modos=None):
    """Corre el KF sobre una trayectoria de mediciones.

    Devuelve dict con: x (K,3) actualizados, P (K,3,3), innov (K,3) con NaN si falta,
    S_diag (K,3), nis (K,), Kg (K,3,3) ganancias y F_usada (K,3,3) para el análisis de sesgo.
    """
    Q = C.Q() if Q is None else Q
    modos = matrices_por_modo() if modos is None else modos
    z, u, puerta = med["z"], med["u"], med["puerta"]
    n = len(z)
    X = np.zeros((n, 3)); PP = np.zeros((n, 3, 3)); KG = np.zeros((n, 3, 3)); FU = np.zeros((n, 3, 3))
    INN = np.full((n, 3), np.nan); SD = np.full((n, 3), np.nan); NIS = np.full(n, np.nan)

    x, P = C.estado_inicial(z[0])
    for k in range(n):
        if k > 0:
            d = 0 if np.isnan(puerta[k - 1]) else int(puerta[k - 1])   # oculta -> cerrada
            F, Bd = modos[d]
            x, P = predecir(x, P, F, Bd, u[k - 1], Q)
            FU[k] = F
        else:
            FU[k] = np.eye(3)
        x, P, e, S, Kf, ok = actualizar(x, P, z[k], C.H, R)
        X[k], PP[k], KG[k] = x, P, Kf
        if e is not None:
            INN[k, ok] = e
            SD[k, ok] = np.diag(S)
            NIS[k] = e @ np.linalg.solve(S, e)         # innovación normalizada (consistencia)
    return dict(x=X, P=PP, innov=INN, S_diag=SD, nis=NIS, Kg=KG, F_usada=FU, t=med["t"])


def sensibilidad_sesgo(res, H=C.H):
    """Cuánto se mueve el estimado si un canal tiene un sesgo constante de 1 °C.

    El KF es lineal en z: un sesgo b en z produce un desvío dx que obedece
        dx-_k = F dx+_{k-1},   dx+_k = dx-_k + K_k (b - H dx-_k).
    Se calcula para b = e_j (cada canal). Devuelve D (K, 3 estados, 3 canales).
    """
    KG, FU = res["Kg"], res["F_usada"]
    n = len(KG)
    D = np.zeros((n, 3, 3)); dx = np.zeros((3, 3))     # columnas: canal j
    for k in range(n):
        dx = FU[k] @ dx
        dx = dx + KG[k] @ (np.eye(3) - H @ dx)
        D[k] = dx
    return D


def intervalo_tp(res, sigma_b=None, z95=1.96):
    """Media y semiancho del 95 % de Tp: varianza del filtro + varianza por sesgo fijo."""
    sigma_b = C.sigma_sesgo() if sigma_b is None else sigma_b
    D = sensibilidad_sesgo(res)
    var_b = np.sum((D[:, 1, :] * sigma_b) ** 2, axis=1)
    var = res["P"][:, 1, 1] + var_b
    return res["x"][:, 1], z95 * np.sqrt(var), np.sqrt(var_b)

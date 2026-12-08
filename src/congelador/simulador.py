"""Integración del gemelo: termostato, puerta y falla de refrigeración.

Simula N trayectorias en paralelo (vectorizado): el bucle recorre el tiempo,
y en cada paso se actualizan todas las trayectorias a la vez.
"""
import numpy as np

from . import parametros as P
from .modelo import f


def _paso(x, u, d, p, dt, metodo):
    """Un paso de integración con entradas constantes durante dt."""
    if metodo == "euler":
        return x + dt * f(x, u, d, p)
    if metodo == "rk4":
        k1 = f(x, u, d, p)
        k2 = f(x + 0.5 * dt * k1, u, d, p)
        k3 = f(x + 0.5 * dt * k2, u, d, p)
        k4 = f(x + dt * k3, u, d, p)
        return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    raise ValueError(f"método desconocido: {metodo}")


def simular(p=None, Te=P.TE_NOMINAL, x0=P.X0, horas=P.HORIZONTE_H, dt=P.DT_INTEG,
            dt_muestreo=P.DT_MUESTREO, puertas=None, termostato=True,
            qc_fijo=0.0, qc_on=P.QC_ON, falla=None, metodo="rk4", n=None):
    """Simula el congelador.

    p          : dict de parámetros (escalares o arreglos de longitud N). Por defecto NOMINAL.
    Te         : ambiente [°C], escalar o arreglo (N,)
    x0         : estado inicial [Ta, Tp, Tw] (3,) o (N, 3)
    puertas    : None (siempre cerrada) o lista de N listas de eventos (t_abre, t_cierra)
    termostato : True -> qc lo decide el termostato; False -> qc = qc_fijo siempre
    falla      : None o (t_ini_s, t_fin_s): refrigeración anulada en ese intervalo
    Devuelve dict con t [s] (muestreado), x (N, K, 3), qc (N, K), d (N, K).
    """
    p = dict(P.NOMINAL if p is None else p)
    # Número de trayectorias: lo dan los parámetros, Te, x0 o las puertas
    tam = [np.size(v) for v in p.values()] + [np.size(Te)]
    if puertas is not None:
        tam.append(len(puertas))
    N = n or max(tam + [np.shape(x0)[0] if np.ndim(x0) == 2 else 1])
    p = {k: np.broadcast_to(np.asarray(v, float), (N,)) for k, v in p.items()}
    Te = np.broadcast_to(np.asarray(Te, float), (N,))

    n_pasos = int(round(horas * 3600 / dt))
    cada = int(round(dt_muestreo / dt))           # pasos entre muestras
    t_int = np.arange(n_pasos + 1) * dt           # instantes de integración

    # Eventos de puerta como arreglos (N, máx. eventos); d(t) se evalúa en cada paso.
    # (Precalcular d para todos los pasos ocuparía ~280 MB con N = 800.)
    m_ev = max([len(ev) for ev in puertas], default=0) if puertas is not None else 0
    ABRE = np.full((N, max(m_ev, 1)), np.inf); CIERRA = np.full((N, max(m_ev, 1)), -np.inf)
    if puertas is not None:
        for j, ev in enumerate(puertas):
            for i, (a, c) in enumerate(ev):
                ABRE[j, i], CIERRA[j, i] = a, c

    def puerta(t):
        return np.any((t >= ABRE) & (t < CIERRA), axis=1).astype(float)

    x = np.broadcast_to(np.asarray(x0, float), (N, 3)).copy()
    encendido = np.zeros(N, bool)                 # extracción inicialmente apagada

    K = n_pasos // cada + 1
    X = np.empty((N, K, 3)); QC = np.empty((N, K)); DD = np.empty((N, K))

    for k in range(n_pasos + 1):
        t = t_int[k]
        d = puerta(t)
        if termostato:
            # Histéresis: enciende si Ta >= -24, apaga si Ta <= -26, si no mantiene
            encendido = np.where(x[:, 0] >= P.T_ON, True,
                                 np.where(x[:, 0] <= P.T_OFF, False, encendido))
            qc = np.where(encendido, qc_on, 0.0)
        else:
            qc = np.full(N, float(qc_fijo))
        if falla is not None and falla[0] <= t < falla[1]:
            qc = np.zeros(N)                      # falla: no hay extracción

        if k % cada == 0:                         # guardar muestra
            i = k // cada
            X[:, i] = x; QC[:, i] = qc; DD[:, i] = d
        if k == n_pasos:
            break
        u = np.stack([qc, Te], axis=-1)
        x = _paso(x, u, d, p, dt, metodo)

    return dict(t=np.arange(K) * dt_muestreo, x=X, qc=QC, d=DD)

"""Evaluación: lectura de la verdad simulada y métricas.

SOLO para calcular errores, cobertura y alarmas. Ningún filtro importa este módulo.
"""
import csv
from pathlib import Path

import numpy as np

from .datos import DATOS

LIM_PRODUCTO = (-50.0, -15.0)


def leer_verdad(escenario, semilla, carpeta=DATOS):
    """Devuelve dict con t, x (K, 3) = [Ta, Tp, Tw] verdaderos y puerta real."""
    ruta = Path(carpeta) / f"{escenario}_{semilla}_verdad.csv"
    with ruta.open(newline="") as f:
        filas = list(csv.DictReader(f))
    t = np.array([float(r["t_s"]) for r in filas])
    x = np.array([[float(r["T_aire_C"]), float(r["T_producto_C"]), float(r["T_pared_C"])]
                  for r in filas])
    puerta = np.array([float(r["puerta_real"]) for r in filas])
    return dict(t=t, x=x, puerta=puerta)


def mascara_estable(verdad, escenario, min_cerrada_s=600.0):
    """Operación estable: puerta cerrada al menos 10 min y fuera de la falla (h 4-6)."""
    t, d = verdad["t"], verdad["puerta"]
    ult_apertura = -np.inf; estable = np.zeros(len(t), bool)
    for k in range(len(t)):
        if d[k] > 0: ult_apertura = t[k]
        estable[k] = (t[k] - ult_apertura) >= min_cerrada_s
    if escenario == "falla":
        estable &= ~((t >= 4 * 3600) & (t < 6 * 3600))
    return estable


def metricas(est, semiancho, verdad_tp, mascara=None):
    """RMSE, sesgo, semiancho medio, cobertura y fracción con semiancho <= 1 °C."""
    m = np.ones(len(est), bool) if mascara is None else mascara
    e = est[m] - verdad_tp[m]
    h = semiancho[m]
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), sesgo=float(np.mean(e)),
                semiancho=float(np.mean(h)), cobertura=float(np.mean(np.abs(e) <= h)),
                cumple_meta=float(np.mean(h <= 1.0)))


def metricas_intervalo(est, lo, hi, verdad_tp, mascara=None):
    """Igual que metricas() pero con intervalo [lo, hi] posiblemente asimétrico."""
    m = np.ones(len(est), bool) if mascara is None else mascara
    e = est[m] - verdad_tp[m]
    ancho = hi[m] - lo[m]
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), sesgo=float(np.mean(e)),
                semiancho=float(np.mean(ancho / 2)),
                cobertura=float(np.mean((lo[m] <= verdad_tp[m]) & (verdad_tp[m] <= hi[m]))),
                cumple_meta=float(np.mean(ancho / 2 <= 1.0)))


def clasificar_alarma(lo, hi, lim=LIM_PRODUCTO):
    """0 = dentro (intervalo completo dentro de [-50, -15]); 1 = fuera (completo fuera);
    2 = indeterminada (el intervalo cruza un límite)."""
    dentro = (lo >= lim[0]) & (hi <= lim[1])
    fuera = (hi < lim[0]) | (lo > lim[1])
    return np.where(dentro, 0, np.where(fuera, 1, 2))

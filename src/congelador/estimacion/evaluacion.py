"""Evaluación: lectura de la verdad simulada.

SOLO para calcular errores, cobertura y alarmas. Ningún filtro importa este módulo.
"""
import csv
from pathlib import Path

import numpy as np

from .datos import DATOS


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

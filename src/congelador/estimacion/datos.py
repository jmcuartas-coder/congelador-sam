"""Adquisición: lectura de las mediciones que reciben los filtros.

Este módulo NO lee el archivo de verdad. Lo que devuelve es exactamente la
información disponible para Kalman y partículas (la misma para ambos).
"""
import csv
from pathlib import Path

import numpy as np

DATOS = Path(__file__).resolve().parents[3] / "examen3" / "datos"
CANALES = ["T_RTD_C", "T_NTC_C", "T_pared_C"]   # orden de z_k (H en config.py)


def _num(s):
    """Convierte una celda a float; celda vacía -> NaN (canal o puerta ausente)."""
    return float(s) if s != "" else np.nan


def leer_mediciones(escenario, semilla, carpeta=DATOS):
    """Devuelve un dict con arreglos de longitud K (una fila cada 10 s).

    t      : tiempo [s]
    u      : (K, 2) entradas [q_c (W), T_e (°C)]
    z      : (K, 3) temperaturas reconstruidas [RTD, NTC, pared] (°C); NaN = ausente
    puerta : (K,)   0/1 si se informa; NaN si está oculta
    """
    ruta = Path(carpeta) / f"{escenario}_{semilla}_mediciones.csv"
    with ruta.open(newline="") as f:
        filas = list(csv.DictReader(f))
    t = np.array([_num(r["t_s"]) for r in filas])
    u = np.array([[_num(r["q_frio_W"]), _num(r["T_amb_C"])] for r in filas])
    z = np.array([[_num(r[c]) for c in CANALES] for r in filas])
    puerta = np.array([_num(r["puerta_conocida"]) for r in filas])
    return dict(t=t, u=u, z=z, puerta=puerta, escenario=escenario, semilla=semilla)

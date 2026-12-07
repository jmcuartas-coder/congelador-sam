"""Eventos de apertura de puerta (Separata, pág. 5).

Las aperturas son eventos con duración, no ruido por muestra:
  - espera hasta la siguiente apertura ~ Exponencial(tasa = 0.5 aperturas/h)
  - duración ~ Uniforme(20, 90) s
  - la espera siguiente empieza al CERRAR, así no hay solapamientos.
"""
import numpy as np

from . import parametros as P


def aperturas_aleatorias(rng, horizonte_s, tasa_h=P.TASA_APERTURA_H,
                         duracion=P.DURACION_APERTURA):
    """Lista de intervalos (t_abre, t_cierra) en segundos para UNA trayectoria."""
    media_espera_s = 3600.0 / tasa_h
    eventos, t = [], 0.0
    while True:
        t += rng.exponential(media_espera_s)          # espera desde el último cierre
        if t >= horizonte_s:
            break
        dur = rng.uniform(*duracion)
        eventos.append((t, min(t + dur, horizonte_s)))
        t += dur
    return eventos


def apertura_manual(t_abre_s, duracion_s=60.0):
    """Una sola apertura determinista (paso 2: 60 s a la hora 2)."""
    return [(t_abre_s, t_abre_s + duracion_s)]


def senal_puerta(eventos, t):
    """Convierte la lista de eventos en d(t) ∈ {0,1} evaluada en los instantes t."""
    d = np.zeros_like(t, dtype=float)
    for a, c in eventos:
        d[(t >= a) & (t < c)] = 1.0
    return d

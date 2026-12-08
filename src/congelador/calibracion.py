"""Calibración en baños virtuales y validación en baños distintos (Separata, sección 3).

Calibración : -40, -30, -20, -10 °C      Validación : -35, -25, -15 °C
La referencia de cada baño tiene un error común N(0, 0.05 °C): todos los sensores
sumergidos en ese baño comparten el mismo error (no se promedia con más muestras).

Modelos de ajuste (mínimos cuadrados lineales, uno por juego de sensores):
  RTD   : T = a + b·R̂                      (la RTD es lineal en T)
  NTC   : 1/(T + 273.15) = A + B·ln R̂      (forma de la ecuación beta: B = 1/beta)
  Pared : T = z − c                          (solo corrige el sesgo)
Los datos de validación NUNCA se usan para ajustar.
"""
import numpy as np

from . import sensores as S

BANOS_CAL = (-40.0, -30.0, -20.0, -10.0)
BANOS_VAL = (-35.0, -25.0, -15.0)
M_MUESTRAS = 60          # muestras por baño (10 min a 10 s)


def medir_banos(s, rng, temperaturas, m=M_MUESTRAS):
    """Simula sumergir los n juegos de sensores en cada baño.

    Devuelve dict con:
      T_true (nb,)        temperatura verdadera de cada baño
      T_ref  (n, nb, m)   lectura de la referencia (verdad + error común del baño)
      rtd, ntc, pared     (n, nb, m) lecturas crudas (R̂ en Ω, o °C para pared)
    """
    n = s["R0"].size
    nb = len(temperaturas)
    T_true = np.asarray(temperaturas, float)
    e_ref = rng.normal(0, S.SIGMA_REF, (n, nb, 1))          # común por baño y realización
    Tb = np.broadcast_to(T_true[None, :, None], (n, nb, m))
    out = dict(T_true=T_true, T_ref=np.broadcast_to(Tb + e_ref, (n, nb, m)))
    for c in ("rtd", "ntc", "pared"):
        ruido = rng.normal(0, S.SIGMA[c], (n, nb, m))
        out[c] = S.leer(Tb, c, s, ruido)
    return out


def _recta(x, y):
    """Ajuste y = p0 + p1·x por mínimos cuadrados, vectorizado por fila.
    x, y: (n, N). Devuelve p0, p1 de forma (n,)."""
    xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
    p1 = ((x - xm) * (y - ym)).sum(1) / ((x - xm) ** 2).sum(1)
    p0 = ym[:, 0] - p1 * xm[:, 0]
    return p0, p1


def calibrar(datos):
    """Coeficientes por juego de sensores a partir de los baños de calibración."""
    n = datos["rtd"].shape[0]
    Tref = datos["T_ref"].reshape(n, -1)
    a, b = _recta(datos["rtd"].reshape(n, -1), Tref)
    A, B = _recta(np.log(datos["ntc"].reshape(n, -1)), 1.0 / (Tref + S.T0K))
    c = (datos["pared"].reshape(n, -1) - Tref).mean(1)
    return dict(a=a, b=b, A=A, B=B, c=c)


def aplicar(cal, lectura, canal):
    """Convierte la lectura cruda a temperatura con los coeficientes calibrados.
    lectura: (n,) o (n, ...) ; los coeficientes se aplican por fila."""
    forma = (-1,) + (1,) * (np.ndim(lectura) - 1)
    k = lambda nombre: cal[nombre].reshape(forma)
    if canal == "rtd":
        return k("a") + k("b") * lectura
    if canal == "ntc":
        return 1.0 / (k("A") + k("B") * np.log(lectura)) - S.T0K
    return lectura - k("c")

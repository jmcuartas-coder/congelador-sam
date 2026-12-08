"""Propagación de incertidumbre de la cadena de medición (enunciado, paso 4).

Se compara la propagación analítica local
        Σ_y ≈ J Σ_θ Jᵀ,      J = ∂f/∂θ evaluado en θ0
con Monte Carlo sobre la MISMA función f, en una condición estable (T = −25 °C).

f(θ) es la cadena evaluada: temperatura verdadera -> sensor -> divisor -> inversión
(sin calibrar) o -> calibración en 4 baños -> inversión calibrada (calibrado).
La cuantización del ADC se trata como una fuente aditiva uniforme de ±½ LSB
(en °C), porque la función round() no es derivable.

Supuesto de la versión calibrada: el ajuste se hace con el PROMEDIO de las
M = 60 muestras de cada baño, así el ruido del baño entra como N(0, σ/√M).
"""
import numpy as np

from . import sensores as S
from .calibracion import BANOS_CAL, M_MUESTRAS

T_OP = -25.0          # condición estable de operación [°C]
A_TOL = dict(R0=0.001, alpha=0.005, R25=0.001, beta=0.005)   # semiancho relativo


# -----------------------------------------------------------------------------
# Definición de las entradas inciertas θ de cada canal
# Cada fuente: (nombre, valor nominal, distribución, parámetro, grupo)
#   'U' -> uniforme ±a  (σ = a/√3)       'N' -> normal con σ
# -----------------------------------------------------------------------------
def fuentes(canal, calibrado):
    f = []
    if canal == "rtd":
        f += [("R0", 100.0, "U", 100.0 * A_TOL["R0"], "tolerancia"),
              ("alpha", 0.00385, "U", 0.00385 * A_TOL["alpha"], "tolerancia")]
    elif canal == "ntc":
        f += [("R25", 10e3, "U", 10e3 * A_TOL["R25"], "tolerancia"),
              ("beta", 3950.0, "U", 3950.0 * A_TOL["beta"], "tolerancia")]
    f += [("b", 0.0, "U", S.TOL_SESGO, "sesgo")]
    if calibrado:
        for i, tb in enumerate(BANOS_CAL):
            f.append((f"e_ref{i+1}", 0.0, "N", S.SIGMA_REF, "referencia baño"))
        for i, tb in enumerate(BANOS_CAL):
            f.append((f"v_bano{i+1}", 0.0, "N", S.SIGMA[canal] / np.sqrt(M_MUESTRAS), "ruido en baños"))
    f += [("v", 0.0, "N", S.SIGMA[canal], "ruido por muestra")]
    return f


def sigmas(fts):
    return np.array([p / np.sqrt(3) if d == "U" else p for _, _, d, p, _ in fts])


def nominal(fts):
    return np.array([v for _, v, _, _, _ in fts])


def muestrear(fts, rng, n):
    cols = []
    for _, v, d, p, _ in fts:
        cols.append(v + (rng.uniform(-p, p, n) if d == "U" else rng.normal(0, p, n)))
    return np.column_stack(cols)


# -----------------------------------------------------------------------------
# La cadena evaluada f(θ) -> temperatura reconstruida [°C]
# th: (n, p) con las columnas en el orden de fuentes(canal, calibrado)
# -----------------------------------------------------------------------------
def _r(canal, T, p1, p2):
    return S.r_rtd(T, p1, p2) if canal == "rtd" else S.r_ntc(T, p1, p2)


def cadena(th, canal, calibrado, T=T_OP):
    th = np.atleast_2d(th)
    col = {nom: th[:, i] for i, (nom, *_) in enumerate(fuentes(canal, calibrado))}
    b, v = col["b"], col["v"]
    if canal == "pared":
        z = T + b + v
        if not calibrado:
            return z
        Tb = np.array(BANOS_CAL)
        zb = Tb[None] + b[:, None] + np.column_stack([col[f"v_bano{i+1}"] for i in range(4)])
        Tref = Tb[None] + np.column_stack([col[f"e_ref{i+1}"] for i in range(4)])
        return z - (zb - Tref).mean(1)

    p1, p2 = (col["R0"], col["alpha"]) if canal == "rtd" else (col["R25"], col["beta"])
    R = _r(canal, T + b + v, p1, p2)                      # resistencia en operación
    if not calibrado:
        return S.invertir_nominal(R, canal)

    # Calibración: 4 baños, ajuste lineal por mínimos cuadrados (como calibracion.py)
    Tb = np.array(BANOS_CAL)
    vb = np.column_stack([col[f"v_bano{i+1}"] for i in range(4)])
    Rb = _r(canal, Tb[None] + b[:, None] + vb, p1[:, None], p2[:, None])
    Tref = Tb[None] + np.column_stack([col[f"e_ref{i+1}"] for i in range(4)])
    if canal == "rtd":
        x, y = Rb, Tref
    else:
        x, y = np.log(Rb), 1.0 / (Tref + S.T0K)
    xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
    m = ((x - xm) * (y - ym)).sum(1) / ((x - xm) ** 2).sum(1)
    c = ym[:, 0] - m * xm[:, 0]
    if canal == "rtd":
        return c + m * R
    return 1.0 / (c + m * np.log(R)) - S.T0K


def jacobiano(canal, calibrado, T=T_OP):
    """J = ∂f/∂θ en θ0 por diferencias centrales (paso relativo a la σ de cada entrada)."""
    fts = fuentes(canal, calibrado)
    th0, sg = nominal(fts), sigmas(fts)
    J = np.empty(len(fts))
    for i in range(len(fts)):
        h = 1e-3 * sg[i]
        tp, tm = th0.copy(), th0.copy()
        tp[i] += h; tm[i] -= h
        J[i] = (cadena(tp, canal, calibrado, T)[0] - cadena(tm, canal, calibrado, T)[0]) / (2 * h)
    return J


def u_cuantizacion(canal, T=T_OP):
    """Incertidumbre estándar de la cuantización: uniforme ±½ LSB -> LSB/√12 [°C]."""
    return 0.0 if canal == "pared" else S.resolucion(T, canal) / np.sqrt(12)


def propagacion_lineal(canal, calibrado, T=T_OP):
    """Devuelve u_y [°C], el vector J, las σ y la contribución (%) de cada fuente."""
    fts = fuentes(canal, calibrado)
    J, sg = jacobiano(canal, calibrado, T), sigmas(fts)
    var_i = (J * sg) ** 2                               # Σθ diagonal: fuentes independientes
    uq2 = u_cuantizacion(canal, T) ** 2
    u = np.sqrt(var_i.sum() + uq2)
    return dict(u=u, J=J, sigmas=sg, aporte=var_i / u**2, aporte_cuant=uq2 / u**2, fuentes=fts)


def monte_carlo(canal, calibrado, rng, n, T=T_OP, escala=1.0):
    """Errores y − T sorteando θ (σ multiplicadas por 'escala') + cuantización."""
    fts = [(a, v, d, p * escala, g) for a, v, d, p, g in fuentes(canal, calibrado)]
    th = muestrear(fts, rng, n)
    e = cadena(th, canal, calibrado, T) - T
    if canal != "pared":
        lsb = S.resolucion(T, canal)
        e = e + rng.uniform(-lsb / 2, lsb / 2, n)
    return e

"""Comprobaciones de la cadena de medición y la calibración."""
import numpy as np

from congelador import sensores as S, calibracion as C
from congelador.aleatorio import generadores

T = np.linspace(-50, 30, 81)


def test_inversion_ideal_exacta():
    """Sin ADC, tolerancias, sesgo ni ruido: invertir R(T) devuelve T."""
    for c, R in (("rtd", S.r_rtd(T, 100, 0.00385)), ("ntc", S.r_ntc(T, 1e4, 3950))):
        assert np.allclose(S.invertir_nominal(R, c), T, atol=1e-9)


def test_error_de_cuantizacion_menor_que_medio_lsb():
    """Con ADC ideal, el error de temperatura no supera ~media resolución."""
    for c in ("rtd", "ntc"):
        R = S.r_rtd(T, 100, 0.00385) if c == "rtd" else S.r_ntc(T, 1e4, 3950)
        Rhat = S.r_desde_codigo(S.adc(R, S.RLIM[c]), S.RLIM[c])
        e = np.abs(S.invertir_nominal(Rhat, c) - T)
        assert np.all(e <= 0.51 * S.resolucion(T, c) + 1e-9)


def test_sin_saturacion_en_rango_de_operacion():
    for c in ("rtd", "ntc"):
        R = S.r_rtd(T, 100, 0.00385) if c == "rtd" else S.r_ntc(T, 1e4, 3950)
        n = S.adc(R, S.RLIM[c])
        assert n.min() > 0 and n.max() < S.NMAX


def test_saturacion_implementada():
    """Resistencia enorme -> código saturado en Nmax y R reconstruida infinita."""
    n = S.adc(np.array([1e15]), S.RLIM["ntc"])
    assert n[0] == S.NMAX and np.isinf(S.r_desde_codigo(n, S.RLIM["ntc"]))[0]


def test_calibracion_corrige_sesgo_sin_ruido():
    """Sin ruido ni error de referencia, la calibración de la RTD es casi exacta
    en baños de validación (solo queda la cuantización)."""
    g = generadores(7)
    s = S.muestrear_sensores(g["sensores"], 50)
    sig, sref = dict(S.SIGMA), S.SIGMA_REF
    try:
        S.SIGMA.update(rtd=0.0, ntc=0.0, pared=0.0); S.SIGMA_REF = 0.0
        cal = C.calibrar(C.medir_banos(s, g["calibracion"], C.BANOS_CAL, m=5))
        val = C.medir_banos(s, g["calibracion"], C.BANOS_VAL, m=5)
    finally:
        S.SIGMA.update(sig); S.SIGMA_REF = sref
    e = C.aplicar(cal, val["rtd"], "rtd") - val["T_true"][None, :, None]
    assert np.abs(e).max() < 0.02
    e = C.aplicar(cal, val["pared"], "pared") - val["T_true"][None, :, None]
    assert np.abs(e).max() < 1e-9


def test_banos_de_validacion_distintos():
    assert not set(C.BANOS_CAL) & set(C.BANOS_VAL)

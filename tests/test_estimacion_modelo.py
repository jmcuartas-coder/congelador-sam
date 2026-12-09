"""Pruebas de la Parte A: discretización y modelo de estimación."""
import numpy as np

from congelador.estimacion import config as C
from congelador.estimacion.modelo_discreto import discretizar, rk4_paso, observabilidad


def test_discretizacion_coincide_con_rk4():
    for d in (0, 1):
        F, Bd = discretizar(d, C.P_NOM, 10.0)
        x = np.array([-24.0, -25.0, -20.0]); u = np.array([250.0, 25.0])
        assert np.allclose(F @ x + Bd @ u, rk4_paso(x, u, d, C.P_NOM, 10.0, 0.5), atol=1e-8)


def test_equilibrio_sin_extraccion():
    F, Bd = discretizar(0, C.P_NOM, 10.0)
    x = np.full(3, 25.0)
    assert np.allclose(F @ x + Bd @ np.array([0.0, 25.0]), x, atol=1e-10)


def test_estable_y_observable():
    F, _ = discretizar(0, C.P_NOM, 10.0)
    assert max(abs(np.linalg.eigvals(F))) < 1
    _, rango, sv = observabilidad(F, C.H)
    assert rango == 3 and sv[-1] < 0.05 * sv[0]      # observable pero débil en Tp


def test_estado_inicial_no_usa_verdad():
    x0, P0 = C.estado_inicial(np.array([-24.8, -25.1, -20.3]))
    assert x0[1] == C.CONSIGNA and np.all(np.linalg.eigvalsh(P0) > 0)

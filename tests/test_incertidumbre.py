"""Comprobaciones de la propagación de incertidumbre."""
import numpy as np
import pytest

from congelador import incertidumbre as U


def _d(canal, cal, nombre):
    J = U.jacobiano(canal, cal)
    nombres = [f[0] for f in U.fuentes(canal, cal)]
    return J[nombres.index(nombre)]


@pytest.mark.parametrize("canal", ["rtd", "ntc", "pared"])
def test_sesgo_y_ruido_pasan_uno_a_uno_sin_calibrar(canal):
    """Sin calibrar, 1 °C de sesgo o de ruido produce 1 °C de error."""
    assert _d(canal, False, "b") == pytest.approx(1.0, abs=1e-3)
    assert _d(canal, False, "v") == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("canal", ["rtd", "ntc", "pared"])
def test_calibracion_anula_la_sensibilidad_al_sesgo(canal):
    """Calibrado, el sesgo fijo del sensor ya no afecta la medida (derivada ~ 0)."""
    assert abs(_d(canal, True, "b")) < 0.02


@pytest.mark.parametrize("canal", ["rtd", "ntc", "pared"])
@pytest.mark.parametrize("cal", [False, True])
def test_lineal_coincide_con_monte_carlo(canal, cal):
    """En operación estable, sqrt(J Σ Jᵀ) y la desviación de Monte Carlo difieren < 2 %."""
    u = U.propagacion_lineal(canal, cal)["u"]
    e = U.monte_carlo(canal, cal, np.random.default_rng(3), 100_000)
    assert e.std() == pytest.approx(u, rel=0.02)

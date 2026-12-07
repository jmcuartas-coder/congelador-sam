"""Pruebas físicas mínimas del gemelo (Separata, pág. 6: "Pruebas físicas mínimas").

Ejecutar:  python -m pytest -v
"""
import numpy as np
import pytest

from congelador import parametros as P
from congelador.modelo import f, matrices, constantes_de_tiempo, constantes_aproximadas
from congelador.simulador import simular
from congelador.puerta import apertura_manual

PN = P.NOMINAL


@pytest.mark.parametrize("d", [0, 1])
def test_f_coincide_con_espacio_de_estados(d):
    """Los balances (1)-(3) y la forma A(d)x + B(d)u deben dar lo mismo."""
    rng = np.random.default_rng(0)
    A, B = matrices(d, PN)
    for _ in range(20):
        x = rng.uniform(-40, 30, 3)
        u = np.array([rng.uniform(0, 300), rng.uniform(20, 30)])
        assert np.allclose(f(x, u, d, PN), A @ x + B @ u)


def test_equilibrio_todo_a_temperatura_ambiente():
    """Todas las temperaturas = Te y qc = 0  ->  derivadas nulas."""
    x = np.array([25.0, 25.0, 25.0])
    u = np.array([0.0, 25.0])
    for d in (0, 1):
        assert np.allclose(f(x, u, d, PN), 0.0)


def test_pared_inicial_es_su_equilibrio():
    """Tw(0) = -20.45 °C es el divisor (Gwe·Te + Gaw·Ta)/(Gwe + Gaw) con Ta = -25."""
    Tw_eq = (PN["Gwe"] * 25 + PN["Gaw"] * (-25)) / (PN["Gwe"] + PN["Gaw"])
    assert Tw_eq == pytest.approx(P.X0[2], abs=0.01)


def test_calentamiento_sin_refrigeracion():
    """qc = 0 con ambiente caliente: las tres temperaturas suben."""
    r = simular(termostato=False, qc_fijo=0.0, horas=2)
    x = r["x"][0]
    assert np.all(np.diff(x[:, 0]) > 0)          # aire sube siempre
    assert x[-1, 1] > x[0, 1]                    # producto también
    assert x[-1, 2] > x[0, 2]                    # pared también


def test_mas_extraccion_enfria_mas():
    """Con extracción constante, más vatios -> aire más frío."""
    a = simular(termostato=False, qc_fijo=100.0, horas=1)["x"][0, -1, 0]
    b = simular(termostato=False, qc_fijo=250.0, horas=1)["x"][0, -1, 0]
    assert b < a


def test_puerta_abierta_entra_mas_calor():
    """Mismo estado inicial: con la puerta abierta el aire termina más caliente."""
    cerrada = simular(termostato=False, qc_fijo=0.0, horas=0.1)
    abierta = simular(termostato=False, qc_fijo=0.0, horas=0.1,
                      puertas=[apertura_manual(0.0, 120.0)])
    assert abierta["x"][0, -1, 0] > cerrada["x"][0, -1, 0]


def test_retraso_del_producto():
    """Sin refrigeración, en 1 h el aire cambia mucho más que el producto."""
    x = simular(termostato=False, qc_fijo=0.0, horas=1)["x"][0]
    dTa, dTp = x[-1, 0] - x[0, 0], x[-1, 1] - x[0, 1]
    assert dTa > 3 * dTp > 0


def test_estabilidad_valores_propios():
    """Todos los valores propios de A son negativos (sistema estable) en ambos modos."""
    for d in (0, 1):
        lam = np.linalg.eigvals(matrices(d, PN)[0])
        assert np.all(lam.real < 0)


def test_aproximacion_de_un_nodo_es_razonable():
    """La tau rápida exacta (aire) se parece a la aproximación C/sum(G) (±30 %)."""
    tau_exacta = constantes_de_tiempo(0, PN)[0]
    tau_aprox = constantes_aproximadas(0, PN)["aire"]
    assert tau_exacta == pytest.approx(tau_aprox, rel=0.3)


def test_convergencia_paso_dinamica_suave():
    """Sin termostato (dinámica suave): dt = 1 s y 0.5 s coinciden punto a punto."""
    kw = dict(termostato=False, qc_fijo=50.0, puertas=[apertura_manual(7200)], horas=12)
    for metodo, tol in (("euler", 1e-2), ("rk4", 1e-6)):
        a = simular(dt=1.0, metodo=metodo, **kw)["x"][0]
        b = simular(dt=0.5, metodo=metodo, **kw)["x"][0]
        assert np.max(np.abs(a - b)) < tol


def test_convergencia_paso_con_termostato():
    """Con termostato, los instantes de conmutación se cuantizan en dt y los ciclos
    se desfasan: Ta punto a punto puede diferir hasta ~ el ancho de la banda (2 °C).
    Por eso se comparan magnitudes que no dependen de la fase:
    producto y pared punto a punto, ciclo de trabajo, número de ciclos y Ta media."""
    kw = dict(puertas=[apertura_manual(7200)], horas=12)
    a = simular(dt=1.0, **kw); b = simular(dt=0.5, **kw)
    xa, xb = a["x"][0], b["x"][0]
    assert np.max(np.abs(xa[:, 1] - xb[:, 1])) < 0.02      # producto [°C]
    assert np.max(np.abs(xa[:, 2] - xb[:, 2])) < 0.05      # pared [°C]
    duty = lambda r: np.mean(r["qc"][0] > 0)
    ciclos = lambda r: np.sum(np.diff((r["qc"][0] > 0).astype(int)) == 1)
    assert abs(duty(a) - duty(b)) < 0.005
    assert abs(ciclos(a) - ciclos(b)) <= 2
    assert abs(xa[:, 0].mean() - xb[:, 0].mean()) < 0.02

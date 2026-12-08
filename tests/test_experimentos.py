"""Comprobaciones de los experimentos de Monte Carlo."""
import numpy as np

from congelador import experimentos as E


def test_escenarios_comparten_realizaciones():
    """Nominal y fuga x2 usan los mismos sensores, puertas y ruido: con la MISMA verdad
    el error de medición sería idéntico; aquí se comprueba que las puertas y la
    temperatura ambiente sorteadas coinciden y que solo cambia el proceso."""
    a = E.corrida(5, 4, "nominal"); b = E.corrida(5, 4, "fuga_x2")
    assert a["puertas"] == b["puertas"]
    err_a = a["med"]["pared"] - a["x"][:, :, 2]
    err_b = b["med"]["pared"] - b["x"][:, :, 2]
    assert np.allclose(err_a, err_b)              # mismo sesgo + ruido de pared
    assert not np.allclose(a["x"], b["x"])        # pero el proceso sí cambia


def test_falla_anula_refrigeracion():
    r = E.corrida(5, 4, "falla")
    m = (r["t"] >= E.FALLA[0]) & (r["t"] < E.FALLA[1])
    assert np.all(r["qc"][:, m] == 0)


def test_fuga_duplicada_aumenta_ciclo_de_trabajo():
    a = E.corrida(5, 20, "nominal"); b = E.corrida(5, 20, "fuga_x2")
    assert np.mean(b["qc"] > 0) > np.mean(a["qc"] > 0)

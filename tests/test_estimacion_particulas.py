"""Pruebas de la Parte C: filtro de partículas."""
import numpy as np

from congelador.estimacion import particulas as PF


def _med(n=50, faltan=()):
    z = np.tile([-25.0, -25.0, -20.45], (n, 1))
    for k in faltan: z[k] = np.nan
    return dict(t=np.arange(n) * 10.0, u=np.tile([0.0, 25.0], (n, 1)), z=z, puerta=np.zeros(n))


def test_remuestreo_sistematico_respeta_pesos():
    rng = np.random.default_rng(0)
    idx = PF.remuestreo_sistematico(np.array([0.0, 0.5, 0.5, 0.0]), rng)
    assert set(idx) <= {1, 2} and np.sum(idx == 1) == 2


def test_percentil_ponderado():
    v = np.arange(1000.0); w = np.full(1000, 1e-3)
    assert abs(PF.percentil_ponderado(v, w, [0.5])[0] - 499.5) < 1


def test_sin_mediciones_conserva_pesos_y_no_remuestrea():
    r = PF.filtrar(_med(faltan=range(10, 20)), N=200, semilla=1)
    assert not r["remuestreo"][10:20].any()
    assert np.allclose(r["neff"][10:20], r["neff"][10])


def test_medicion_absurda_es_falla_controlada():
    m = _med(); m["z"][30] += 80.0
    r = PF.filtrar(m, N=200, semilla=1)
    assert r["falla"][30] and np.all(np.isfinite(r["x"]))

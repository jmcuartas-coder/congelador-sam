"""Pruebas de la Parte B: pasos del filtro de Kalman."""
import numpy as np

from congelador.estimacion import config as C, kalman as KF


def _pre():
    x0, P0 = C.estado_inicial(np.array([-25.0, -25.2, -20.3]))
    F, Bd = KF.matrices_por_modo()[0]
    return KF.predecir(x0, P0, F, Bd, np.array([250.0, 25.0]), C.Q())


def test_joseph_igual_a_forma_simple_y_definida_positiva():
    x, P = _pre(); z = np.array([-25.1, -25.0, -20.2])
    _, Pj, _, _, Kf, _ = KF.actualizar(x, P, z)
    K = Kf; Ps = (np.eye(3) - K @ C.H) @ P
    assert np.allclose(Pj, Ps, atol=1e-12) and np.allclose(Pj, Pj.T)
    assert np.linalg.eigvalsh(Pj).min() > 0


def test_actualizar_reduce_incertidumbre():
    x, P = _pre(); _, Pp, *_ = KF.actualizar(x, P, np.array([-25.1, -25.0, -20.2]))
    assert np.all(np.diag(Pp) <= np.diag(P) + 1e-15)


def test_sin_mediciones_solo_prediccion():
    x, P = _pre(); xn, Pn, e, S, Kf, ok = KF.actualizar(x, P, np.full(3, np.nan))
    assert e is None and np.allclose(xn, x) and np.allclose(Pn, P) and not ok.any()


def test_canal_faltante_omite_fila():
    x, P = _pre(); _, _, e, S, Kf, ok = KF.actualizar(x, P, np.array([-25.1, np.nan, -20.2]))
    assert S.shape == (2, 2) and np.allclose(Kf[:, 1], 0)


def test_sensibilidad_sesgo_aire_pasa_a_tp():
    # un sesgo constante en los canales de aire debe desplazar Tp en el mismo sentido
    n = 400
    med = dict(t=np.arange(n) * 10.0, u=np.tile([0.0, 25.0], (n, 1)),
               z=np.tile([-25.0, -25.0, -20.45], (n, 1)), puerta=np.zeros(n))
    D = KF.sensibilidad_sesgo(KF.filtrar(med))
    assert D[-1, 1, 0] > 0 and D[-1, 1, 1] > 0

"""Discretización exacta del modelo de la separata y análisis de observabilidad.

Con entrada constante en el intervalo (retenedor de orden cero):
    x_{k+1} = F x_k + B_Delta u_k,   F = e^{A dt},   B_Delta = int_0^dt e^{A tau} B dtau

Ambas se obtienen con UNA exponencial de la matriz aumentada (Van Loan):
    expm([[A, B], [0, 0]] dt) = [[F, B_Delta], [0, I]]
Esto no exige que A sea invertible (la separata lo advierte).
"""
import numpy as np
from scipy.linalg import expm

from ..modelo import matrices      # A(d), B(d) del examen 2 (ecuación 4 de la separata)


def discretizar(d, p, dt=10.0):
    """Devuelve (F, B_Delta) para el modo de puerta d (0 cerrada, 1 abierta)."""
    A, B = matrices(d, p)
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A
    M[:n, n:] = B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]


def rk4_paso(x, u, d, p, dt_total=10.0, h=1.0):
    """Integra dx/dt = A x + B u con RK4 de paso h durante dt_total (para verificar)."""
    A, B = matrices(d, p)
    f = lambda x: A @ x + B @ u
    for _ in range(int(round(dt_total / h))):
        k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def observabilidad(F, H, n=3):
    """Matriz O = [H; HF; ...; HF^{n-1}], su rango y sus valores singulares."""
    bloques, M = [], np.eye(F.shape[0])
    for _ in range(n):
        bloques.append(H @ M)
        M = F @ M
    O = np.vstack(bloques)
    sv = np.linalg.svd(O, compute_uv=False)
    return O, np.linalg.matrix_rank(O), sv

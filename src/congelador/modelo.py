"""Modelo térmico de tres nodos: ecuaciones (1)-(3) y forma de espacio de estados (4).

Estados  x = [Ta, Tp, Tw]  (aire interior, producto, pared)   [°C]
Entradas u = [qc, Te]      (extracción [W], ambiente [°C])
Puerta   d ∈ {0, 1}        (cerrada / abierta)

Todas las funciones aceptan parámetros escalares o arreglos (una entrada por
trayectoria), de modo que se pueden simular N trayectorias a la vez.
"""
import numpy as np


def f(x, u, d, p):
    """Derivadas dx/dt [K/s] según los balances de energía (1)-(3).

    x : (..., 3) temperaturas [Ta, Tp, Tw]
    u : (..., 2) entradas [qc, Te]
    d : (...)    estado de la puerta (0 ó 1)
    p : dict de parámetros (escalares o arreglos con la forma de x[..., 0])
    """
    Ta, Tp, Tw = x[..., 0], x[..., 1], x[..., 2]
    qc, Te = u[..., 0], u[..., 1]
    g = p["Gs"] + p["Gd"] * d                      # infiltración sello + puerta [W/K]

    # (1) Aire: recibe de pared, producto y exterior; la refrigeración extrae qc
    dTa = (p["Gaw"] * (Tw - Ta) + p["Gap"] * (Tp - Ta) + g * (Te - Ta) - qc) / p["Ca"]
    # (2) Producto: solo intercambia con el aire
    dTp = p["Gap"] * (Ta - Tp) / p["Cp"]
    # (3) Pared: intercambia con el exterior y con el aire
    dTw = (p["Gwe"] * (Te - Tw) + p["Gaw"] * (Ta - Tw)) / p["Cw"]

    return np.stack([dTa, dTp, dTw], axis=-1)


def matrices(d, p):
    """Matrices A(d) y B(d) de la ecuación (4), con parámetros escalares."""
    g = p["Gs"] + p["Gd"] * d
    Ca, Cp, Cw = p["Ca"], p["Cp"], p["Cw"]
    A = np.array([
        [-(p["Gaw"] + p["Gap"] + g) / Ca, p["Gap"] / Ca, p["Gaw"] / Ca],
        [p["Gap"] / Cp, -p["Gap"] / Cp, 0.0],
        [p["Gaw"] / Cw, 0.0, -(p["Gwe"] + p["Gaw"]) / Cw],
    ])
    B = np.array([
        [-1.0 / Ca, g / Ca],
        [0.0, 0.0],
        [0.0, p["Gwe"] / Cw],
    ])
    return A, B


def constantes_de_tiempo(d, p):
    """Constantes de tiempo exactas del sistema acoplado: tau_i = -1/lambda_i [s]."""
    A, _ = matrices(d, p)
    lam = np.linalg.eigvals(A)
    return np.sort(-1.0 / lam.real)


def constantes_aproximadas(d, p):
    """Aproximación de un nodo: tau = C / (suma de G conectadas) [s]."""
    g = p["Gs"] + p["Gd"] * d
    return dict(
        aire=p["Ca"] / (p["Gaw"] + p["Gap"] + g),
        producto=p["Cp"] / p["Gap"],
        pared=p["Cw"] / (p["Gwe"] + p["Gaw"]),
    )


def carga_estable(p, Te, Ta):
    """Calor que entra al aire en estado estable con puerta cerrada [W].

    En estado estable Tp = Ta (el producto no aporta) y la pared es un
    divisor: entra por la serie Gwe-Gaw y por el sello Gs en paralelo.
    """
    G_serie = p["Gwe"] * p["Gaw"] / (p["Gwe"] + p["Gaw"])
    return (G_serie + p["Gs"]) * (Te - Ta)

"""Configuración de los estimadores: H, x0, P0, Q, R y sesgos.

Cada valor indica de dónde sale. Nada aquí usa la verdad simulada.
La versión de Q se registra porque cambia durante el desarrollo (ver README).
"""
import numpy as np

from ..parametros import NOMINAL

DT = 10.0                                   # periodo de muestreo [s]
P_NOM = dict(NOMINAL)                       # parámetros nominales de la separata
CONSIGNA = -25.0                            # consigna de aire [°C]
BANDA = (-26.0, -24.0)                      # banda del termostato [°C]

# --- Medición: z = H x + v, x = [Ta, Tp, Tw] ----------------------------------
H = np.array([[1.0, 0.0, 0.0],              # RTD  -> aire
              [1.0, 0.0, 0.0],              # NTC  -> aire
              [0.0, 0.0, 1.0]])             # pared-> pared (no se promedia con aire)

# Ruido por muestra (separata, confirmado con semillas 101-105 en e3_a_preparar.py)
SIGMA_V = np.array([0.15, 0.35, 0.20])      # [°C] RTD, NTC, pared
R = np.diag(SIGMA_V ** 2)


def sigma_sesgo():
    """Desviación del error FIJO por trayectoria de cada canal [°C], a -25 °C.

    Se propaga desde las tolerancias de la separata (uniforme ±a -> sigma = a/sqrt(3)):
      RTD : sesgo de canal ±0.3; R0 ±0.1 % -> dT = dR0/(R0*alpha); alpha ±0.5 % -> dT = T*dalpha/alpha
      NTC : sesgo de canal ±0.3; beta ±0.5 % y R25 ±0.1 % por la sensibilidad de 1/T = 1/T25 + ln(R/R25)/beta
      pared: sesgo de canal ±0.3
    No es ruido blanco: no se reduce al promediar muestras. Por eso NO va en R
    (Kalman lo trataría como independiente entre muestras) y se combina aparte.
    """
    u = lambda a: a / np.sqrt(3.0)
    T, TK, T25, alpha, beta = -25.0, 248.15, 298.15, 0.00385, 3950.0
    rtd = np.sqrt(u(0.3) ** 2 + (u(0.001) / alpha) ** 2 + (abs(T) * u(0.005)) ** 2)
    ln_r = beta * (1 / TK - 1 / T25)                       # ln(R/R25) a -25 °C
    ntc = np.sqrt(u(0.3) ** 2 + (TK ** 2 * ln_r / beta * u(0.005)) ** 2
                  + (TK ** 2 / beta * u(0.001)) ** 2)
    pared = u(0.3)
    return np.array([rtd, ntc, pared])


# --- Ruido de proceso Q (por paso de 10 s) -------------------------------------
# Versión 1 (física, sin puerta): ver e3_a_preparar.py para la deducción.
#   aire    : conmutación del termostato dentro del intervalo (q registrado != q real)
#             + incertidumbre de ±10 % en Ca y en las conductancias
#   producto: ±10 % en Gap/Cp con |Ta - Tp| <= 1 °C
#   pared   : ±10 % en Gaw/Cw con Ta - Tw ≈ 4.5 °C
SIGMA_W_V1 = dict(aire=0.06, producto=1e-4, pared=0.002)    # [°C por paso]

# Versión 2 (CONGELADA tras la Parte B, solo con semillas de desarrollo 101-105):
#   con v1 el NIS medio fue 4-5 (debe ser ≈ 3 = número de canales) y Tp quedó sesgada
#   hasta +0.8 °C con puerta oculta: el calor no modelado se le atribuía al producto.
#   Barrido de sigma_aire con regla fijada antes: mínimo RMSE medio con cobertura >= 0.95.
#   Físicamente: una apertura oculta mete ~1 °C por paso y una conmutación hasta 0.42 °C.
SIGMA_W = dict(aire=0.3, producto=1e-4, pared=0.002)
VERSION_Q = "v2-barrido-desarrollo"


def Q(sig=None):
    s = SIGMA_W if sig is None else sig
    return np.diag([s["aire"] ** 2, s["producto"] ** 2, s["pared"] ** 2])


# --- Estado inicial ---------------------------------------------------------------
def estado_inicial(z0):
    """x0 y P0 a partir de la PRIMERA medición y de información de diseño.

    Ta0: fusión RTD+NTC por inverso de la varianza (examen 2).
         var = ruido fusionado + sesgo fusionado.
    Tw0: lectura de pared; var = ruido + sesgo.
    Tp0: no se mide. Supuesto: el congelador ya operaba en régimen; el producto,
         por su inercia, está en el promedio del aire, que el termostato mantiene
         en la banda [-26, -24] -> Tp0 ~ U(-26, -24): media -25, sigma = 2/sqrt(12).
    """
    w = (1 / SIGMA_V[:2] ** 2) / np.sum(1 / SIGMA_V[:2] ** 2)
    sb = sigma_sesgo()
    var_ruido_a = 1 / np.sum(1 / SIGMA_V[:2] ** 2)
    var_sesgo_a = np.sum((w * sb[:2]) ** 2)
    ta0 = w @ z0[:2]
    tw0 = z0[2]
    x0 = np.array([ta0, CONSIGNA, tw0])
    P0 = np.diag([var_ruido_a + var_sesgo_a,
                  ((BANDA[1] - BANDA[0]) / np.sqrt(12)) ** 2,
                  SIGMA_V[2] ** 2 + sb[2] ** 2])
    return x0, P0

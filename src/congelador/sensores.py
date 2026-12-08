"""Cadena de medición (Separata, sección 3).

Etapas de un canal resistivo (RTD o NTC):

  T verdadera ──(+ sesgo + ruido)──> T vista por el sensor
              ──R(T)──────────────> resistencia [Ω]
              ──divisor────────────> V = Vref·R/(Rlim+R)
              ──ADC 16 bit─────────> código n = round(Nmax·V/Vref), 0 ≤ n ≤ Nmax
              ──reconstrucción─────> V̂ = n·Vref/Nmax  ->  R̂ = Rlim·V̂/(Vref − V̂)
              ──inversión──────────> T̂ (con parámetros nominales o calibrados)

Canal de pared (no resistivo): z_w = Tw + b_w + v_w.

Nota sobre Vref: divisor y ADC usan la MISMA referencia, así que n depende solo de
la razón R/(Rlim+R) (medición ratiométrica) y el error de Vref se cancela.
Por eso no se incluye como fuente de incertidumbre (no se cuenta dos veces).
"""
import numpy as np

# --- Constantes de la cadena ----------------------------------------------
VREF = 3.3                      # referencia común divisor/ADC [V]
NBITS = 16
NMAX = 2**NBITS - 1             # 65535
RLIM = dict(rtd=100.0, ntc=100e3)   # resistencia del divisor [Ω]
T0K = 273.15                    # °C -> K

NOMINAL = dict(R0=100.0, alpha=0.00385, R25=10e3, beta=3950.0)

# Tolerancias (semiancho de la uniforme, relativo o absoluto)
TOL_REL = dict(R0=0.001, R25=0.001, alpha=0.005, beta=0.005)
TOL_SESGO = 0.3                 # sesgo por canal, uniforme ±0.3 °C

# Ruido por muestra (normal) [°C]
SIGMA = dict(rtd=0.15, ntc=0.35, pared=0.20)
SIGMA_REF = 0.05                # error común de la referencia de cada baño [°C]


# --- Modelos de los sensores (T en °C) --------------------------------------
def r_rtd(T, R0, alpha):
    """RTD: R = R0 (1 + alpha T)."""
    return R0 * (1.0 + alpha * T)


def r_ntc(T, R25, beta):
    """NTC: R = R25 exp(beta (1/(T+273.15) - 1/298.15))."""
    return R25 * np.exp(beta * (1.0 / (T + T0K) - 1.0 / 298.15))


def t_rtd(R, R0, alpha):
    """Inversión RTD."""
    return (R / R0 - 1.0) / alpha


def t_ntc(R, R25, beta):
    """Inversión NTC."""
    return 1.0 / (1.0 / 298.15 + np.log(R / R25) / beta) - T0K


# --- Divisor + ADC ----------------------------------------------------------
def adc(R, Rlim):
    """Código del ADC ideal de 16 bits con saturación en [0, Nmax]."""
    V = VREF * R / (Rlim + R)
    return np.clip(np.round(NMAX * V / VREF), 0, NMAX)


def r_desde_codigo(n, Rlim):
    """Reconstruye V a partir del código y luego R. n = Nmax (saturado) -> R = inf."""
    V = n * VREF / NMAX
    with np.errstate(divide="ignore"):
        return Rlim * V / (VREF - V)


# --- Realizaciones de los sensores ------------------------------------------
def muestrear_sensores(rng, n, tolerancias=True, sesgos=True):
    """Parámetros verdaderos de n juegos de sensores (uno por trayectoria).

    Se sortean UNA VEZ por trayectoria: R0, R25 (±0.1 %), alpha, beta (±0.5 %)
    y un sesgo por canal (±0.3 °C). Siempre se consume el mismo número de
    aleatorios, aunque se desactiven, para no alterar las demás fuentes.
    """
    s = {}
    for k, v in NOMINAL.items():
        u = rng.uniform(-1, 1, n)
        s[k] = v * (1 + TOL_REL[k] * u) if tolerancias else np.full(n, v)
    for c in ("rtd", "ntc", "pared"):
        b = rng.uniform(-TOL_SESGO, TOL_SESGO, n)
        s["b_" + c] = b if sesgos else np.zeros(n)
    return s


# --- Lectura de un canal ----------------------------------------------------
def leer(T, canal, s, ruido, usar_adc=True):
    """Lectura de un canal ANTES de invertir.

    T      : temperatura verdadera, forma (n,) o (n, K) [°C]
    canal  : "rtd", "ntc" o "pared"
    s      : dict de parámetros verdaderos (de muestrear_sensores)
    ruido  : arreglo con la forma de T (ya escalado en °C), o 0
    Devuelve R̂ [Ω] para canales resistivos, o z_w [°C] para la pared.
    """
    T = np.asarray(T, float)
    forma = (-1,) + (1,) * (T.ndim - 1)          # para que (n,) actúe por trayectoria
    b = s["b_" + canal].reshape(forma)
    Ts = T + b + ruido                            # el ruido entra ANTES de la conversión eléctrica
    if canal == "pared":
        return Ts
    if canal == "rtd":
        R = r_rtd(Ts, s["R0"].reshape(forma), s["alpha"].reshape(forma))
    else:
        R = r_ntc(Ts, s["R25"].reshape(forma), s["beta"].reshape(forma))
    return r_desde_codigo(adc(R, RLIM[canal]), RLIM[canal]) if usar_adc else R


def invertir_nominal(Rhat, canal):
    """Inversión con parámetros nominales (sin calibrar)."""
    if canal == "rtd":
        return t_rtd(Rhat, NOMINAL["R0"], NOMINAL["alpha"])
    if canal == "ntc":
        return t_ntc(Rhat, NOMINAL["R25"], NOMINAL["beta"])
    return Rhat                                   # pared: ya está en °C


def resolucion(T, canal):
    """Cambio de temperatura equivalente a 1 LSB del ADC [°C/LSB]."""
    h = 1e-3
    f = r_rtd if canal == "rtd" else r_ntc
    p = (NOMINAL["R0"], NOMINAL["alpha"]) if canal == "rtd" else (NOMINAL["R25"], NOMINAL["beta"])
    Rl = RLIM[canal]
    razon = lambda t: f(t, *p) / (Rl + f(t, *p))
    dn_dT = NMAX * (razon(T + h) - razon(T - h)) / (2 * h)
    return 1.0 / np.abs(dn_dT)

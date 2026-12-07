"""Parámetros nominales del congelador (Separata SAM 2026-2, pág. 3-4).

Convención de unidades (SI):
    capacidades C  [J/K]   -> energía para subir 1 K un cuerpo
    conductancias G [W/K]  -> vatios que pasan por cada kelvin de diferencia
    temperaturas    [°C]   (las diferencias en °C y K son iguales)
    potencia qc     [W]    (vatios térmicos extraídos, no eléctricos)
    tiempo          [s]
"""

# --- Modelo térmico --------------------------------------------------------
NOMINAL = dict(
    Ca=6_000.0,    # capacidad del aire interior            [J/K]
    Cp=60_000.0,   # capacidad del producto (medicamento)   [J/K]
    Cw=30_000.0,   # capacidad de las paredes               [J/K]
    Gaw=8.0,       # aire <-> pared                         [W/K]
    Gap=3.0,       # aire <-> producto                      [W/K]
    Gwe=0.8,       # pared <-> ambiente exterior            [W/K]
    Gs=0.15,       # ambiente -> aire por el sello (siempre) [W/K]
    Gd=12.0,       # ambiente -> aire extra con puerta abierta [W/K]
)

TE_NOMINAL = 25.0                       # ambiente exterior [°C]
X0 = (-25.0, -25.0, -20.45)             # estado inicial [Ta, Tp, Tw] en °C
QC_ON = 250.0                           # extracción encendida [W]

# --- Termostato (ideal, con histéresis) ------------------------------------
T_ON = -24.0     # enciende si Ta >= -24 °C
T_OFF = -26.0    # apaga    si Ta <= -26 °C

# --- Simulación ------------------------------------------------------------
HORIZONTE_H = 12.0      # horas
DT_INTEG = 1.0          # paso de integración [s]
DT_MUESTREO = 10.0      # una muestra cada 10 s

# --- Aperturas de puerta ---------------------------------------------------
TASA_APERTURA_H = 0.5           # aperturas por hora (esperas exponenciales)
DURACION_APERTURA = (20.0, 90.0)  # duración uniforme [s]

# --- Límites del caso académico --------------------------------------------
RANGO_PRODUCTO = (-50.0, -15.0)  # intervalo de almacenamiento [°C]

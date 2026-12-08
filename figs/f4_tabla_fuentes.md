| Fuente | Distribución | Unidad | Momento de sorteo | Tipo |
|---|---|---|---|---|
| Ca, Cp, Cw | Uniforme ±10 % del nominal | J/K | Una vez por trayectoria | Parámetro del proceso |
| Gaw, Gap, Gwe, Gs, Gd | Uniforme ±10 % del nominal | W/K | Una vez por trayectoria | Parámetro del proceso |
| Te (ambiente) | Uniforme [23, 27] | °C | Una vez por trayectoria | Parámetro del proceso |
| Aperturas de puerta | Espera exponencial (0.5/h), duración U[20, 90] s | s | Eventos durante la trayectoria | Perturbación con duración |
| R0 (RTD) | Uniforme ±0.1 % | Ω | Una vez por trayectoria | Sesgo fijo por realización |
| alpha (RTD) | Uniforme ±0.5 % | 1/K | Una vez por trayectoria | Sesgo fijo por realización |
| R25 (NTC) | Uniforme ±0.1 % | Ω | Una vez por trayectoria | Sesgo fijo por realización |
| beta (NTC) | Uniforme ±0.5 % | K | Una vez por trayectoria | Sesgo fijo por realización |
| Sesgo por canal b (RTD, NTC, pared) | Uniforme ±0.3 | °C | Una vez por trayectoria | Sesgo fijo por realización |
| Ruido v (RTD, NTC, pared) | Normal σ = 0.15 / 0.35 / 0.20 | °C | Cada muestra (10 s) | Ruido por muestra |
| Referencia de cada baño | Normal σ = 0.05 | °C | Una vez por baño, común a todos los sensores del baño | Error común |
| Cuantización ADC | Uniforme ±½ LSB (0.014 °C RTD, 0.001 °C NTC a −25 °C) | °C | Cada muestra | Ruido por muestra (despreciable) |
| Vref | — | V | — | Se cancela (divisor y ADC comparten referencia): no se incluye |

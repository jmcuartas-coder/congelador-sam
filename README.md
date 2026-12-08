# Gemelo digital del congelador de medicamentos — SAM 2026-2 (UTP)

Proyecto de Sistemas Avanzados de Medición (prof. Germán A. Holguín L.).
Rama `examen-2`: gemelo térmico, cadena de medición e incertidumbre.
Rama `examen-3`: estimadores (Kalman lineal y filtro de partículas).

## Instalación

```bash
py -m venv .venv
# Windows: .venv\Scripts\activate    |  Linux/Mac: source .venv/bin/activate
py -m pip install numpy scipy matplotlib pytest
```

## Ejecución

```bash
py -m pytest -v                    # pruebas físicas y de la cadena de medición
py scripts/f1_f2_gemelo.py         # fases 1-2: gemelo, termostato y puerta
py scripts/f1_desfase_dt.py        # explica el desfase del termostato entre dt = 1 y 0.5 s
py scripts/f3_cadena_medida.py     # fase 3: cadena de medida, calibración y validación
py scripts/f4_incertidumbre.py     # fase 4: presupuesto de incertidumbre, J Σ Jᵀ vs Monte Carlo
```

## Estructura

| Archivo | Contenido |
|---|---|
| `src/congelador/parametros.py` | Parámetros nominales y condiciones del caso (separata) |
| `src/congelador/modelo.py` | Balances (1)-(3), matrices A(d), B(d), constantes de tiempo |
| `src/congelador/simulador.py` | Integración RK4/Euler, termostato con histéresis, puerta, falla |
| `src/congelador/puerta.py` | Aperturas manual y aleatorias (exponencial 0.5/h, U[20,90] s) |
| `src/congelador/aleatorio.py` | Un generador por fuente de incertidumbre a partir de una semilla |
| `src/congelador/sensores.py` | RTD, NTC, pared, divisor, ADC 16 bit, inversión, tolerancias |
| `src/congelador/calibracion.py` | Baños virtuales, ajuste por mínimos cuadrados, validación |
| `src/congelador/incertidumbre.py` | Fuentes de incertidumbre, Jacobiano, propagación lineal y Monte Carlo de la cadena |
| `tests/test_fisica.py` | Pruebas físicas mínimas de la separata |
| `tests/test_cadena.py` | Inversión, cuantización, saturación y calibración |
| `tests/test_incertidumbre.py` | Sensibilidades y concordancia lineal vs Monte Carlo |
| `scripts/` | Experimentos que generan figuras y tablas |

## Semillas

Desarrollo: 101–105. Prueba: 201–205. Cada semilla se divide en generadores
independientes por fuente (`aleatorio.FUENTES`) para que los escenarios
comparados compartan las mismas realizaciones.

## Registro de decisiones

1. **Integrador RK4 con dt = 1 s.** La constante de tiempo más rápida es la del
   aire con puerta abierta (≈ 250 s), así que dt = 1 s es ≥ 250 veces menor.
   Euler también converge (diferencia dt 1 vs 0.5 s < 0.01 °C).
2. **Prueba de convergencia con termostato.** La primera versión comparaba Ta punto
   a punto entre dt = 1 s y 0.5 s y falló (diferencia ≈ 2 °C). Causa: los instantes
   de conmutación del termostato se cuantizan en dt y los ciclos se desfasan; no es
   error de integración (sin termostato la diferencia es < 1e-6 °C con RK4).
   Corrección: comparar magnitudes independientes de la fase (Tp, Tw, ciclo de
   trabajo, número de ciclos, Ta media).
3. **Puerta** evaluada al inicio de cada paso; las duraciones se cuantizan a dt.
4. **Vref no es fuente de incertidumbre.** Divisor y ADC comparten la referencia:
   n depende solo de R/(Rlim+R) (medición ratiométrica) y el error de Vref se cancela.
5. **Ruido y sesgo antes de la conversión eléctrica** (separata): T_sensor = T + b + v.
6. **Calibración por mínimos cuadrados lineales**, un ajuste por juego de sensores:
   RTD T = a + b·R̂; NTC 1/(T+273.15) = A + B·ln R̂ (forma de la ecuación beta);
   pared: solo corrección de sesgo. 60 muestras por baño. La referencia de cada baño
   tiene un error común N(0, 0.05 °C). Validación en baños distintos.
7. **Propagación local vs Monte Carlo en T = −25 °C.** J por diferencias centrales;
   Σθ diagonal (fuentes independientes; uniformes con σ = a/√3). La cuantización se
   trata como uniforme ±½ LSB porque round() no es derivable. En la versión calibrada
   el ajuste usa el promedio de las 60 muestras de cada baño (ruido σ/√60).
   La aproximación local es válida para la cadena (u_MC/u_lin ≈ 1 hasta k = 40 veces
   las incertidumbres); no para salidas con umbrales (termostato, excursiones).

## Uso de IA

Se usó Claude (Anthropic) como asistente para estructurar y escribir código,
que fue ejecutado, revisado y verificado por la autora mediante las pruebas
de `tests/` y la comparación con cálculos a mano.

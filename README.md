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
py scripts/f5_experimentos.py      # fase 5: escenarios, mejora y convergencia (semilla de desarrollo 101)
py scripts/f6_validacion.py        # fase 6: métricas y decisión (semilla de prueba 201)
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
| `src/congelador/experimentos.py` | Corridas de Monte Carlo con el gemelo completo, escenarios, métricas y excursiones |
| `tests/test_fisica.py` | Pruebas físicas mínimas de la separata |
| `tests/test_cadena.py` | Inversión, cuantización, saturación y calibración |
| `tests/test_incertidumbre.py` | Sensibilidades y concordancia lineal vs Monte Carlo |
| `tests/test_experimentos.py` | Realizaciones comunes entre escenarios, falla y fuga |
| `scripts/` | Experimentos que generan figuras y tablas |

## Semillas

Desarrollo: 101 (diseño y elección de la mejora, `f5`). Prueba: 201 (solo evaluación, `f6`).
Cada corrida usa N = 800 trayectorias. Cada semilla se divide en generadores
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
8. **Mejora de medición elegida con la semilla de desarrollo** por una regla fijada
   antes de evaluar: menor RMSE con cobertura ≥ 0.94. Candidatos: RTD, NTC, fusión
   RTD+NTC por inverso de varianza y promedios móviles de 3 y 6 muestras. Los promedios
   se descartan: el aire cambia rápido por el termostato y su retraso rompe la cobertura.
9. **Operación estable** = puerta cerrada hace ≥ 10 min y fuera de la falla y su
   recuperación (hasta que Ta vuelve a ≤ −24 °C). Con 0 excursiones se reporta la cota
   superior 95 % de la probabilidad, 3/N.
10. **Recuperación del producto:** tras la falla el aire vuelve a la banda en minutos,
    pero Tp regresa con una constante de horas; se reporta su subida y el residuo a las 12 h.

## Uso de IA

Se usó Claude (Anthropic) como asistente para estructurar y escribir código,
que fue ejecutado, revisado y verificado por la autora mediante las pruebas
de `tests/` y la comparación con cálculos a mano.

---

## Examen 3 (rama `examen-3`): Kalman lineal y partículas

**Simulador elegido:** Simulador de referencia del docente (`examen3/simulador/`, sin modificar;
procedencia: material del curso SAM 2026-2, prof. G. A. Holguín). No se reevalúa el gemelo del examen 2.

```bash
py examen3/generar_datos.py        # genera examen3/datos/ (4 escenarios x semillas 101-105 y 201-205)
py -m pytest -v                    # pruebas (incluye tests/test_estimacion_*.py)
py scripts/e3_a_preparar.py        # Parte A: discretización, observabilidad, R, Q, x0 y P0
py scripts/e3_b_kalman.py          # Parte B: Kalman paso a paso, faltantes, Q v1 -> barrido -> Q v2
py scripts/e3_c_particulas.py      # Parte C: PF bootstrap N=200/1000 frente al KF; empobrecimiento en Tp
py scripts/e3_d_experimentos.py    # Parte D: evaluación final con semillas de prueba 201-205 (tabla única y alarmas)
```

| Archivo | Contenido |
|---|---|
| `src/congelador/estimacion/datos.py` | Adquisición: lee SOLO las mediciones (lo que ven los filtros) |
| `src/congelador/estimacion/modelo_discreto.py` | F y B_Delta exactas (matriz aumentada), observabilidad |
| `src/congelador/estimacion/config.py` | H, R, sesgos, Q, x0 y P0 justificados |
| `src/congelador/estimacion/kalman.py` | KF: predicción, actualización (Joseph, solve), canales faltantes, sensibilidad al sesgo |
| `src/congelador/estimacion/particulas.py` | PF bootstrap: log-pesos, N_eff, remuestreo sistemático, percentiles antes de remuestrear |
| `src/congelador/estimacion/evaluacion.py` | Lee la verdad simulada; operación estable y métricas (solo para evaluar) |

Semillas: 101-105 desarrollo; 201-205 prueba (solo con parámetros congelados).
Los datos no se versionan (`examen3/datos/` en `.gitignore`): se regeneran con el script.

### Registro de decisiones (examen 3)
1. **Discretización exacta** con la exponencial de la matriz aumentada (no exige A invertible);
   coincide con RK4 a 1e-12 °C en 10 s.
2. **R = ruido por muestra** (0.15, 0.35, 0.20 °C, confirmado en desarrollo). El sesgo fijo por
   trayectoria (hasta 0.41 °C) no es blanco: no se mete en R, se combina aparte en la incertidumbre.
3. **Q versión 1 (física, sin puerta):** conmutación del termostato dentro del intervalo y ±10 % en Ca
   -> sigma_aire = 0.06 °C por paso.
4. **x0/P0 sin verdad:** aire y pared desde la primera medición; Tp0 ~ U(-26, -24) por la banda del termostato.
5. **Q versión 2 (corrección):** con v1 el NIS medio fue 4-5 (ideal 3) y Tp quedó sesgada hasta +0.8 °C
   con puerta oculta: el calor no modelado se atribuía al producto. Barrido de sigma_aire en desarrollo
   con regla fijada antes (mínimo RMSE medio con cobertura >= 0.95) -> sigma_aire = 0.3 °C por paso. Congelada.
6. **Intervalo de Tp:** varianza del filtro P_pp + varianza por sesgo fijo, propagada con la sensibilidad
   (lineal) del filtro a un sesgo constante en cada canal.
7. **PF bootstrap con el mismo modelo, Q, R, x0/P0 y señales que el KF.** Verosimilitudes todas nulas
   (min d² > 100): falla numérica registrada, medición no informativa, pesos conservados.
   Hallazgo: la nube colapsa en Tp (pesos casi independientes de Tp, remuestreo en ~70 % de los pasos,
   Q_pp diminuta y N_eff ≈ 1 en aperturas ocultas). El intervalo del PF subestima la incertidumbre de Tp
   (cobertura 0.5-0.8 en desarrollo). La regularización (reponer covarianza) se probó y no lo evita.
8. **Evaluación final (Parte D)** con semillas de prueba 201-205 y todo congelado: KF RMSE 0.14-0.19 °C,
   cobertura 0.97-1.00, semiancho 0.52 °C, sin falsas alarmas. PF RMSE 0.24-0.32 °C, cobertura 0.43-0.54.
   RTD ingenua: RMSE 0.66 °C (1.08 en la falla) y falsas alarmas en la falla. No hubo excursiones reales.

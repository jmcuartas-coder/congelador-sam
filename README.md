# Gemelo digital del congelador de medicamentos — SAM 2026-2 (UTP)

Proyecto de Sistemas Avanzados de Medición (prof. Germán A. Holguín L.).
Rama `examen-2`: gemelo térmico, cadena de medición e incertidumbre.
Rama `examen-3`: estimadores (Kalman lineal y filtro de partículas).

## Instalación

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  Linux/Mac: source .venv/bin/activate
pip install numpy scipy matplotlib pytest
```

## Ejecución

```bash
python -m pytest -v              # pruebas físicas del gemelo
python scripts/f1_f2_gemelo.py   # fases 1-2: figuras en figs/ y resumen en figs/f1_f2_resumen.txt
```

## Estructura

| Archivo | Contenido |
|---|---|
| `src/congelador/parametros.py` | Parámetros nominales y condiciones del caso (separata) |
| `src/congelador/modelo.py` | Balances (1)-(3), matrices A(d), B(d), constantes de tiempo |
| `src/congelador/simulador.py` | Integración RK4/Euler, termostato con histéresis, puerta, falla |
| `src/congelador/puerta.py` | Aperturas manual y aleatorias (exponencial 0.5/h, U[20,90] s) |
| `src/congelador/aleatorio.py` | Un generador por fuente de incertidumbre a partir de una semilla |
| `tests/test_fisica.py` | Pruebas físicas mínimas de la separata |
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

## Uso de IA

Se usó Claude (Anthropic) como asistente para estructurar y escribir código,
que fue ejecutado, revisado y verificado por la autora mediante las pruebas
de `tests/` y la comparación con cálculos a mano.

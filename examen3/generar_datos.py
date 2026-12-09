"""Genera los datos del examen 3 con el Simulador de referencia del docente.

Procedencia: examen3/simulador/simulador_referencia_examen_3.py, suministrado por
el prof. G. A. Holguín (SAM 2026-2). Se usa SIN MODIFICAR.

Ejecutar desde la raíz del repo:   py examen3/generar_datos.py   (≈ 1 min)
Salida: examen3/datos/<escenario>_<semilla>_mediciones.csv y ..._verdad.csv

- Semillas 101-105: DESARROLLO (diseñar y ajustar los filtros).
- Semillas 201-205: PRUEBA (solo se evalúan al final, con parámetros congelados).
- Los archivos *_verdad.csv solo los lee la evaluación, nunca un filtro.
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "examen3" / "simulador"))
from simulador_referencia_examen_3 import simulate   # noqa: E402

ESCENARIOS = ["nominal", "puerta_oculta", "perdida", "falla"]
SEMILLAS_DESARROLLO = [101, 102, 103, 104, 105]
SEMILLAS_PRUEBA = [201, 202, 203, 204, 205]


def main():
    salida = RAIZ / "examen3" / "datos"
    for semilla in SEMILLAS_DESARROLLO + SEMILLAS_PRUEBA:
        for esc in ESCENARIOS:
            simulate(seed=semilla, scenario=esc, out=str(salida), dt=1.0)
    # Comprobación de convergencia temporal del simulador (una semilla, dt = 0.5 s)
    simulate(seed=101, scenario="falla", out=str(salida / "dt05"), dt=0.5)


if __name__ == "__main__":
    main()

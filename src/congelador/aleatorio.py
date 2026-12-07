"""Generadores aleatorios independientes por fuente (números aleatorios comunes).

Cada semilla produce un generador separado para cada fuente de incertidumbre.
Así, al cambiar un escenario (p. ej. duplicar Gs) las demás fuentes siguen
dando exactamente los mismos números y la comparación entre escenarios es justa.
"""
import numpy as np

# El orden es parte del contrato: agregar fuentes AL FINAL para no alterar las existentes.
FUENTES = (
    "parametros",   # C, G y ambiente (una vez por trayectoria)
    "puerta",       # tiempos y duraciones de apertura
    "sensores",     # tolerancias R0, R25, alpha, beta y sesgos (una vez por trayectoria)
    "ruido_rtd",    # ruido por muestra
    "ruido_ntc",
    "ruido_pared",
    "calibracion",  # error común de la referencia de cada baño
)


def generadores(semilla):
    """Devuelve dict {fuente: np.random.Generator} derivado de una sola semilla."""
    hijos = np.random.SeedSequence(semilla).spawn(len(FUENTES))
    return {nombre: np.random.default_rng(s) for nombre, s in zip(FUENTES, hijos)}

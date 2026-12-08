"""Explica la falla de la primera prueba de convergencia (dt = 1 s vs 0.5 s).

Muestra que con termostato las dos simulaciones tienen la misma forma pero
quedan corridas en el tiempo: al inicio coinciden y al final están desfasadas.


Ejecutar desde la raíz del repo:   py scripts/f1_desfase_dt.py
Salida: figs/f1_desfase_dt.png
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from congelador.simulador import simular

a = simular(dt=1.0)      # paso de 1 s
b = simular(dt=0.5)      # paso de 0.5 s
th = a["t"] / 3600

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for k, (t0, t1, tit) in enumerate(((0.0, 0.3, "Inicio (0 - 0.3 h): coinciden"),
                                   (11.7, 12.0, "Final (11.7 - 12 h): corridas en el tiempo"))):
    m = (th >= t0) & (th <= t1)
    ax[k].plot(th[m], a["x"][0, m, 0], color="tab:blue", label="$T_a$, dt = 1 s")
    ax[k].plot(th[m], b["x"][0, m, 0], "--", color="tab:red", label="$T_a$, dt = 0.5 s")
    ax[k].plot(th[m], a["x"][0, m, 1], color="tab:orange", label="$T_p$, dt = 1 s")
    ax[k].plot(th[m], b["x"][0, m, 1], ":", color="k", label="$T_p$, dt = 0.5 s")
    ax[k].set_title(tit, fontsize=9); ax[k].set_xlabel("Tiempo [h]"); ax[k].grid(alpha=.3)
ax[0].set_ylabel("Temperatura [°C]"); ax[1].legend(fontsize=7, loc="lower right")
fig.tight_layout()
salida = RAIZ / "figs" / "f1_desfase_dt.png"
fig.savefig(salida, dpi=200)

d = np.abs(a["x"][0] - b["x"][0])
print(f"Diferencia máxima Ta en la primera media hora: {d[th <= 0.5, 0].max():.3f} °C")
print(f"Diferencia máxima Ta en la última media hora:  {d[th >= 11.5, 0].max():.3f} °C")
print(f"Diferencia máxima Tp en las 12 h:              {d[:, 1].max():.4f} °C")
print("Figura guardada en", salida)

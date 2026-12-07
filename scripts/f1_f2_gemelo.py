"""Fases 1-2: verificación del gemelo determinista, termostato y puerta.

Ejecutar desde la raíz del repo:   python scripts/f1_f2_gemelo.py
Genera figuras en figs/ y un resumen numérico en figs/f1_f2_resumen.txt
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from congelador import parametros as P
from congelador.modelo import constantes_de_tiempo, constantes_aproximadas, carga_estable
from congelador.simulador import simular
from congelador.puerta import apertura_manual, aperturas_aleatorias
from congelador.aleatorio import generadores

FIG = RAIZ / "figs"; FIG.mkdir(exist_ok=True)
PN = P.NOMINAL
H = 3600.0
COL = dict(Ta="tab:blue", Tp="tab:orange", Tw="tab:gray")
lineas = []                                   # resumen numérico


def log(s=""):
    print(s); lineas.append(s)


def trazar_estados(ax, r, titulo=None):
    th = r["t"] / H
    for i, (nom, c) in enumerate(COL.items()):
        ax.plot(th, r["x"][0, :, i], color=c, label=f"$T_{{{nom[1]}}}$")
    ax.set_xlabel("Tiempo [h]"); ax.set_ylabel("Temperatura [°C]")
    ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=8)
    if titulo:
        ax.set_title(titulo, fontsize=9)


# --- 1. Constantes de tiempo y balance estable --------------------------------
log("== Constantes de tiempo ==")
for d in (0, 1):
    ap = constantes_aproximadas(d, PN)
    ex = constantes_de_tiempo(d, PN)
    log(f"puerta d={d}: aprox aire={ap['aire']:.0f} s, pared={ap['pared']:.0f} s, "
        f"producto={ap['producto']:.0f} s | exactas (-1/lambda) = {np.round(ex, 0)} s")

q_in = carga_estable(PN, P.TE_NOMINAL, -25.0)
log(f"\nCarga estable (puerta cerrada, Ta=Tp=-25): {q_in:.1f} W "
    f"-> ciclo de trabajo esperado = {q_in / P.QC_ON:.3f}")
log(f"Calor extra con puerta abierta: Gd*(Te-Ta) = {PN['Gd'] * 50:.0f} W (vs {P.QC_ON:.0f} W)")

# --- 2. Calentamiento sin refrigeración / enfriamiento al encender -------------
r_cal = simular(termostato=False, qc_fijo=0.0)
r_enf = simular(termostato=False, qc_fijo=P.QC_ON, x0=(25.0, 25.0, 25.0))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
trazar_estados(ax[0], r_cal, "Sin refrigeración ($q_c=0$) desde el estado inicial")
trazar_estados(ax[1], r_enf, "Extracción fija 250 W desde 25 °C")
fig.tight_layout(); fig.savefig(FIG / "f1_calentamiento_enfriamiento.png", dpi=200)

log("\n== Calentamiento / enfriamiento ==")
log(f"Sin refrigeración, 12 h: Ta {r_cal['x'][0,0,0]:.2f} -> {r_cal['x'][0,-1,0]:.2f} °C, "
    f"Tp {r_cal['x'][0,0,1]:.2f} -> {r_cal['x'][0,-1,1]:.2f} °C")
log(f"Extracción fija 250 W, 12 h: Ta 25 -> {r_enf['x'][0,-1,0]:.2f} °C, "
    f"Tp 25 -> {r_enf['x'][0,-1,1]:.2f} °C")

# --- 3. Paso de integración 1 s vs 0.5 s ---------------------------------------
a = simular(dt=1.0); b = simular(dt=0.5)
dif = np.abs(a["x"][0] - b["x"][0]).max(0)
duty = lambda r: np.mean(r["qc"][0] > 0)
log("\n== dt = 1 s vs 0.5 s (termostato, 12 h) ==")
log(f"max |dif| Ta={dif[0]:.3f} (desfase de ciclos), Tp={dif[1]:.4f}, Tw={dif[2]:.4f} °C")
log(f"ciclo de trabajo: {duty(a):.4f} vs {duty(b):.4f}; "
    f"Ta media: {a['x'][0,:,0].mean():.3f} vs {b['x'][0,:,0].mean():.3f} °C")

# --- 4. Apertura manual de 60 s a la hora 2 vs puerta cerrada ------------------
cerr = simular()
man = simular(puertas=[apertura_manual(2 * H, 60.0)])
fig, ax = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True,
                       gridspec_kw=dict(height_ratios=[3, 1]))
for r, et, ls in ((cerr, "cerrada", "--"), (man, "apertura 60 s", "-")):
    th = r["t"] / H
    ax[0].plot(th, r["x"][0, :, 0], ls, color="tab:blue", label=f"$T_a$ {et}")
    ax[0].plot(th, r["x"][0, :, 1], ls, color="tab:orange", label=f"$T_p$ {et}")
    ax[1].step(th, r["qc"][0], ls, where="post", color="tab:green")
ax[0].axvspan(2, 2 + 60 / H, color="red", alpha=0.2, label="puerta abierta")
ax[0].axhline(P.T_ON, color="k", lw=0.6); ax[0].axhline(P.T_OFF, color="k", lw=0.6)
ax[0].set_ylabel("Temperatura [°C]"); ax[0].legend(fontsize=7, ncol=2); ax[0].grid(alpha=0.3)
ax[1].set_ylabel("$q_c$ [W]"); ax[1].set_xlabel("Tiempo [h]"); ax[1].grid(alpha=0.3)
ax[1].set_xlim(1.8, 2.6)
fig.tight_layout(); fig.savefig(FIG / "f2_puerta_manual.png", dpi=200)

k0 = int(2 * H / P.DT_MUESTREO)
k1 = k0 + int(1800 / P.DT_MUESTREO)        # ventana de 30 min tras abrir
log("\n== Apertura manual (h 2, 60 s) vs cerrada, mismo estado inicial ==")
log(f"max Ta en 30 min: abierta {man['x'][0,k0:k1,0].max():.2f} vs cerrada "
    f"{cerr['x'][0,k0:k1,0].max():.2f} °C")
log(f"max dif Tp en 12 h: {np.abs(man['x'][0,:,1]-cerr['x'][0,:,1]).max():.4f} °C")

# --- 5. Aperturas aleatorias (semilla de desarrollo 101) ------------------------
rng = generadores(101)["puerta"]
ev = aperturas_aleatorias(rng, P.HORIZONTE_H * H)
ale = simular(puertas=[ev])
fig, ax = plt.subplots(figsize=(9, 3))
trazar_estados(ax, ale, f"Termostato + aperturas aleatorias (semilla 101, {len(ev)} aperturas)")
for a_, c_ in ev:
    ax.axvspan(a_ / H, c_ / H, color="red", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "f2_aperturas_aleatorias.png", dpi=200)

log("\n== Aperturas aleatorias, semilla 101 ==")
for a_, c_ in ev:
    log(f"  abre {a_/H:6.3f} h, dura {c_-a_:5.1f} s")
# Verificación estadística del generador de aperturas
n_tot, dur = [], []
for s in range(1000):
    e = aperturas_aleatorias(np.random.default_rng(s), P.HORIZONTE_H * H)
    n_tot.append(len(e)); dur += [c - a for a, c in e]
log(f"1000 trayectorias: aperturas medias en 12 h = {np.mean(n_tot):.2f} "
    f"(~ {P.TASA_APERTURA_H * 12:.0f} esperado, algo menos por el tiempo abierto); "
    f"duración media = {np.mean(dur):.1f} s (esperado 55 s)")

(FIG / "f1_f2_resumen.txt").write_text("\n".join(lineas), encoding="utf-8")
print("\nFiguras guardadas en", FIG)

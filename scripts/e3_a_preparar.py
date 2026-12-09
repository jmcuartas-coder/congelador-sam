"""Examen 3 · Parte A: preparar la información para los filtros.

1. Discretización exacta F, B_Delta y su verificación contra RK4 (h = 1 y 0.5 s).
2. Pruebas físicas del modelo discreto y convergencia del simulador (dt 1 vs 0.5 s).
3. Observabilidad: rango y valores singulares (qué tan "visible" es Tp).
4. Errores de los sensores en semillas de DESARROLLO (101-105) -> R y sesgos.
5. Deducción física de Q (versión 1).
6. Justificación de x0 y P0.

La verdad simulada se usa aquí SOLO con semillas de desarrollo y SOLO para
caracterizar sensores (diseño), nunca dentro de un filtro.

Ejecutar desde la raíz del repo (antes: py examen3/generar_datos.py):
    py scripts/e3_a_preparar.py
Salidas: figs/e3_a_resumen.txt, figs/e3_a_lo_que_ve_el_filtro.png, figs/e3_a_errores_sensores.png
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from congelador.estimacion import config as C                       # noqa: E402
from congelador.estimacion.datos import leer_mediciones, DATOS       # noqa: E402
from congelador.estimacion.evaluacion import leer_verdad             # noqa: E402
from congelador.estimacion.modelo_discreto import (                  # noqa: E402
    discretizar, rk4_paso, observabilidad)

FIG = RAIZ / "figs"; FIG.mkdir(exist_ok=True)
DESARROLLO = [101, 102, 103, 104, 105]
lineas = []


def log(s=""):
    print(s, flush=True); lineas.append(s)


if not (DATOS / "nominal_101_mediciones.csv").exists():
    sys.exit("Faltan datos: ejecute primero  py examen3/generar_datos.py")

p = C.P_NOM
np.set_printoptions(precision=6, suppress=False)

# ---------------------------------------------------------------- 1. Discretización
log("=== 1. Discretización exacta (dt = 10 s) ===")
for d in (0, 1):
    F, Bd = discretizar(d, p, C.DT)
    log(f"Puerta d={d}\nF =\n{F}\nB_Delta =\n{Bd}")
    rng = np.random.default_rng(0)
    peor = {1.0: 0.0, 0.5: 0.0}
    for _ in range(50):                       # estados y entradas variados
        x = rng.uniform(-30, 25, 3); u = np.array([rng.choice([0, 250.0]), rng.uniform(23, 27)])
        exacta = F @ x + Bd @ u
        for h in peor:
            peor[h] = max(peor[h], np.max(np.abs(rk4_paso(x, u, d, p, C.DT, h) - exacta)))
    log(f"  max |RK4 - exacta| en 10 s: h=1 s -> {peor[1.0]:.2e} °C ; h=0.5 s -> {peor[0.5]:.2e} °C")

# ---------------------------------------------------------------- 2. Pruebas físicas
log("\n=== 2. Pruebas físicas del modelo discreto ===")
F0, B0 = discretizar(0, p, C.DT)
Te = 25.0
x_eq = np.array([Te, Te, Te]); u_off = np.array([0.0, Te])
log(f"Equilibrio (todo a Te, q=0): |x+ - x| = {np.max(np.abs(F0 @ x_eq + B0 @ u_off - x_eq)):.1e} °C")
x = np.array([-25.0, -25.0, -20.45])
for _ in range(360): x = F0 @ x + B0 @ u_off            # 1 h sin refrigeración
log(f"1 h sin refrigeración desde [-25,-25,-20.45]: x = {np.round(x, 2)} (todo sube; Tp se retrasa)")
log(f"Radio espectral de F (cerrada) = {max(abs(np.linalg.eigvals(F0))):.6f} < 1 (estable)")
v1 = leer_verdad("falla", 101); v05 = leer_verdad("falla", 101, DATOS / "dt05")
log(f"Simulador dt 1 vs 0.5 s (falla, 101): max |dTp| = {np.max(np.abs(v1['x'][:,1]-v05['x'][:,1])):.4f} °C"
    f" ; Tp max = {v1['x'][:,1].max():.3f} vs {v05['x'][:,1].max():.3f} °C")

# ---------------------------------------------------------------- 3. Observabilidad
log("\n=== 3. Observabilidad ===")
O, rango, sv = observabilidad(F0, C.H)
from congelador.modelo import matrices                                # noqa: E402
lam = np.linalg.eigvals(matrices(0, p)[0]).real
log(f"rango(O) = {rango} de 3 ; valores singulares = {np.round(sv, 4)} ; razón max/min = {sv[0]/sv[-1]:.0f}")
log(f"Constantes de tiempo (puerta cerrada): {np.round(np.sort(-1/lam)/3600, 3)} h")
log("Lectura: Tp es observable (rango 3) pero débilmente: solo se ve a través del aire (Gap)"
    " y con dinámica de horas. El estimado de Tp dependerá mucho de x0, P0 y del modelo.")

# ---------------------------------------------------------------- 4. Sensores -> R
log("\n=== 4. Errores de los sensores (semillas de desarrollo) ===")
sb = C.sigma_sesgo()
sesgos, ruidos = [], []
for s in DESARROLLO:
    m = leer_mediciones("nominal", s); v = leer_verdad("nominal", s)
    ref = np.column_stack([v["x"][:, 0], v["x"][:, 0], v["x"][:, 2]])   # aire, aire, pared
    e = m["z"] - ref
    sesgos.append(e.mean(axis=0)); ruidos.append(e.std(axis=0, ddof=1))
sesgos, ruidos = np.array(sesgos), np.array(ruidos)
log("semilla | sesgo RTD NTC pared | ruido RTD NTC pared   [°C]")
for s, b, r in zip(DESARROLLO, sesgos, ruidos):
    log(f"  {s}  | {b[0]:+.3f} {b[1]:+.3f} {b[2]:+.3f} | {r[0]:.3f} {r[1]:.3f} {r[2]:.3f}")
log(f"Ruido medio      : {np.round(ruidos.mean(0), 3)}  vs separata {C.SIGMA_V} -> R = diag(sigma_v^2)")
log(f"Sesgo: sigma teórica (tolerancias) = {np.round(sb, 3)} ; dispersión observada = {np.round(sesgos.std(0, ddof=1), 3)}")
log("El sesgo es fijo en toda la trayectoria (no es ruido blanco): no va en R; se combina aparte.")

# ---------------------------------------------------------------- 5. Q física (v1)
log("\n=== 5. Deducción física de Q (versión 1) ===")
cambios, pasos, encendido = 0, 0, 0
for s in DESARROLLO:
    q = leer_mediciones("nominal", s)["u"][:, 0]
    cambios += np.sum(np.diff(q) != 0); pasos += len(q) - 1; encendido += np.mean(q > 0)
pc = cambios / pasos; duty = encendido / len(DESARROLLO)
salto = 250.0 * C.DT / p["Ca"]                     # °C si q estuvo mal todo el intervalo
s_conm = np.sqrt(pc * salto ** 2 / 3)               # instante de conmutación ~ U(0, dt)
s_param = (0.1 / np.sqrt(3)) * salto * np.sqrt(duty)  # ±10 % en Ca sobre el enfriamiento
s_puerta = np.sqrt(0.5 * 55 / 3600) * (p["Gd"] * 50 * C.DT / p["Ca"])
log(f"Fracción de intervalos con conmutación del termostato: {pc:.3f} ; ciclo útil {duty:.3f}")
log(f"Peor caso por paso: 250 W x 10 s / Ca = {salto:.3f} °C")
log(f"sigma por conmutación = {s_conm:.3f} ; por ±10 % en Ca = {s_param:.3f} -> "
    f"aire v1 = {np.hypot(s_conm, s_param):.3f} °C/paso (config v1: {C.SIGMA_W_V1['aire']})")
log(f"(Informativo) puerta oculta: ~{p['Gd']*50*C.DT/p['Ca']:.2f} °C por paso abierto, "
    f"sigma promedio {s_puerta:.3f}. NO incluida en v1.")
log(f"Producto: Gap/Cp x |Ta-Tp|<=1 °C x 10 s x 10 % = {p['Gap']/p['Cp']*1*C.DT*0.1:.1e} -> 1e-4 (conservador)")
log(f"Pared: Gaw/Cw x 4.5 °C x 10 s x 10 % = {p['Gaw']/p['Cw']*4.5*C.DT*0.1:.1e} -> 2e-3 (conservador)")
log(f"Q v1 = diag({C.Q(C.SIGMA_W_V1).diagonal()})")

# ---------------------------------------------------------------- 6. x0, P0
log("\n=== 6. Estado inicial (información disponible, sin verdad) ===")
m = leer_mediciones("nominal", 101)
x0, P0 = C.estado_inicial(m["z"][0])
log(f"x0 = {np.round(x0, 3)} ; sigma0 = {np.round(np.sqrt(P0.diagonal()), 3)} °C")
log(f"Semiancho 95 % inicial de Tp = {1.96*np.sqrt(P0[1,1]):.2f} °C (> 1 °C: la meta se evalúa en operación estable)")

(FIG / "e3_a_resumen.txt").write_text("\n".join(lineas), encoding="utf-8")

# ---------------------------------------------------------------- Figuras
m = leer_mediciones("falla", 101); v = leer_verdad("falla", 101)
th = m["t"] / 3600
fig, ax = plt.subplots(figsize=(9, 4))
ax.axvspan(4, 6, color="C1", alpha=0.12, label="Falla de refrigeración")
ax.plot(th, m["z"][:, 0], ".", ms=1.5, color="C0", alpha=0.5, label="RTD (medida)")
ax.plot(th, m["z"][:, 1], ".", ms=1.5, color="C2", alpha=0.4, label="NTC (medida)")
ax.plot(th, m["z"][:, 2], ".", ms=1.5, color="0.5", alpha=0.5, label="Pared (medida)")
ax.plot(th, v["x"][:, 1], color="C3", lw=2.2, label="Producto VERDADERO (no se mide)")
ax.axhline(-15, color="k", ls="--", lw=0.8); ax.text(0.1, -15.6, "Límite del producto −15 °C", fontsize=8)
ax.set_xlabel("Tiempo (h)"); ax.set_ylabel("Temperatura (°C)")
ax.set_title("Lo que ve el filtro (puntos) y lo que queremos estimar (rojo) · falla, semilla 101")
ax.legend(loc="upper right", fontsize=8, markerscale=6); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "e3_a_lo_que_ve_el_filtro.png", dpi=150)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
xs = np.arange(len(DESARROLLO)); nombres = ["RTD", "NTC", "Pared"]
for j in range(3):
    axs[0].bar(xs + (j - 1) * 0.27, sesgos[:, j], 0.27, label=nombres[j])
    axs[1].bar(xs + (j - 1) * 0.27, ruidos[:, j], 0.27, label=nombres[j])
    axs[1].axhline(C.SIGMA_V[j], color=f"C{j}", ls="--", lw=0.8)
axs[0].axhspan(-0.3, 0.3, color="0.85", zorder=0, label="Sesgo de canal ±0.3")
for a, t in zip(axs, ["Sesgo fijo por trayectoria (°C)", "Ruido por muestra σ (°C) · -- separata"]):
    a.set_xticks(xs); a.set_xticklabels(DESARROLLO); a.set_xlabel("Semilla"); a.set_title(t); a.grid(alpha=0.3)
axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "e3_a_errores_sensores.png", dpi=150)
print("\nListo: figs/e3_a_resumen.txt y dos figuras.")

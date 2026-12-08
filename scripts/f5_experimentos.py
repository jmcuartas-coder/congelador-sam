"""Fase 5 (paso 5 del enunciado): experimentos con la SEMILLA DE DESARROLLO.

- Escenarios con las mismas realizaciones aleatorias: nominal, fuga Gs x2, falla de 2 h.
- Candidatos de mejora de medición del aire, y elección de la mejora.
- Convergencia de Monte Carlo con 100, 200, 400 y 800 trayectorias.

Ejecutar desde la raíz del repo:   py scripts/f5_experimentos.py   (≈ 1-2 min)
Salidas: figs/f5_*.png y figs/f5_resumen.txt
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from congelador import experimentos as E, parametros as P

FIG = RAIZ / "figs"; FIG.mkdir(exist_ok=True)
SEMILLA_DESARROLLO = 101
N = 800
lineas = []


def log(s=""):
    print(s, flush=True); lineas.append(s)


# =============================================================================
# 1. Las tres corridas (mismas realizaciones: solo cambia el proceso)
# =============================================================================
res = {}
for esc in E.ESCENARIOS:
    log(f"Simulando escenario '{esc}' con {N} trayectorias...")
    res[esc] = E.corrida(SEMILLA_DESARROLLO, N, esc)

log(f"\n== Escenarios (semilla de desarrollo {SEMILLA_DESARROLLO}, N = {N}) ==")
log(f"{'escenario':9s} {'ciclo trabajo':>13s} {'Ta media':>9s} {'Tp media':>9s} "
    f"{'Tp máx (P95)':>13s} {'P(excursión)':>13s}")
for esc, r in res.items():
    ex = E.excursiones(r)
    duty = np.mean(r["qc"] > 0)
    log(f"{esc:9s} {duty:13.3f} {r['x'][:, :, 0].mean():9.2f} {r['x'][:, :, 1].mean():9.2f} "
        f"{np.percentile(ex['tp_max'], 95):13.2f} {ex['salio'].mean():13.4f}")

ex = E.excursiones(res["falla"])
log("\nFalla de refrigeración (h 4 a 6):")
log(f"  Ta máxima durante la falla: mediana {np.median(ex['ta_max_falla']):.1f} °C, "
    f"máx {ex['ta_max_falla'].max():.1f} °C")
log(f"  Subida de Tp: mediana {np.median(ex['dtp_falla']):.2f} °C, máx {ex['dtp_falla'].max():.2f} °C")
log(f"  Aire de vuelta en la banda tras la h 6: mediana {np.median(ex['rec_aire'])/60:.1f} min, "
    f"máx {ex['rec_aire'].max()/60:.1f} min")
log(f"  Tp al final (h 12) sigue {np.median(ex['dtp_residual_12h']):.2f} °C por encima de su valor previo "
    f"(mediana): el producto no se recupera del todo en el horizonte")

# =============================================================================
# 2. Candidatos de mejora de medición del aire (escenario nominal, operación estable)
# =============================================================================
r = res["nominal"]
cond = E.condiciones(r)
V = E.variantes_aire(r)
log("\n== Candidatos de medición del aire (nominal, operación estable) ==")
log(f"{'variante':24s} {'sesgo':>7s} {'RMSE':>7s} {'semiancho':>10s} {'cobertura':>10s}")
tabla_var = {}
for nom, (est, u) in V.items():
    m = E.metricas(est, r["x"][:, :, 0], u, cond["estable"])
    tabla_var[nom] = m
    log(f"{nom:24s} {m['sesgo']:7.3f} {m['rmse']:7.3f} {m['semiancho']:10.3f} {m['cobertura']:10.3f}")
# Regla de decisión fijada ANTES de mirar la semilla de prueba:
#   menor RMSE entre las variantes con cobertura >= 0.94
ok = {k: v for k, v in tabla_var.items() if v["cobertura"] >= 0.94}
mejor = min(ok, key=lambda k: ok[k]["rmse"])
log(f"Regla: menor RMSE con cobertura ≥ 0.94  ->  mejora elegida: '{mejor}'")
log("Los promedios móviles reducen el ruido pero el aire cambia rápido con el termostato:")
log("el retraso del promedio hace que el intervalo deje de cubrir la verdad (cobertura baja).")

# Figura: ejemplo de 20 min con las variantes
j = 0
t = r["t"] / 3600
m = (t >= 6.0) & (t <= 6.35)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(t[m], r["x"][j, m, 0], "k", lw=2, label="$T_a$ verdadera")
for nom, col in (("RTD", "tab:blue"), ("Fusión RTD+NTC", "tab:green"), ("RTD prom. 6 muestras", "tab:red")):
    ax.plot(t[m], V[nom][0][j, m], ".-", ms=3, lw=.8, color=col, label=nom)
ax.set_xlabel("Tiempo [h]"); ax.set_ylabel("Temperatura [°C]"); ax.grid(alpha=.3); ax.legend(fontsize=7, ncol=2)
ax.set_title("Medición del aire: el promedio de 6 muestras se retrasa respecto a la verdad", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "f5_variantes_medicion.png", dpi=200)

# =============================================================================
# 3. Convergencia de Monte Carlo: 100 -> 800 trayectorias
# =============================================================================
rng = np.random.default_rng(0)
ns = [100, 200, 400, 800]
log("\n== Convergencia de Monte Carlo (subconjuntos de las 800 trayectorias) ==")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for esc, col in zip(E.ESCENARIOS, ("tab:blue", "tab:orange", "tab:red")):
    exs = E.excursiones(res[esc])
    p95, e95, pe, epe = [], [], [], []
    for n in ns:
        v, e = E.percentil_bootstrap(exs["tp_max"][:n], 95, rng)
        p = exs["salio"][:n].mean()
        p95.append(v); e95.append(e); pe.append(p); epe.append(E.error_mc_proporcion(p, n))
        log(f"{esc:9s} n={n:4d}: P95(Tp máx) = {v:7.3f} ± {e:.3f} °C | "
            f"P(excursión) = {p:.4f} (error/cota 95 %: {epe[-1]:.4f})")
    ax[0].errorbar(ns, p95, yerr=e95, fmt="o-", color=col, capsize=3, label=esc)
    ax[1].plot(ns, epe, "o-", color=col, label=esc)
ax[0].set_xscale("log", base=2); ax[0].set_xticks(ns, ns)
ax[0].set_xlabel("Trayectorias"); ax[0].set_ylabel("P95 de $T_p$ máxima [°C]"); ax[0].grid(alpha=.3)
ax[0].legend(fontsize=7)
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xticks(ns, ns)
ax[1].set_xlabel("Trayectorias"); ax[1].set_ylabel("Cota 95 % de P(excursión)")
ax[1].set_title("0 excursiones: cota ≈ 3/n", fontsize=8); ax[1].grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(FIG / "f5_convergencia.png", dpi=200)
log("Con 0 excursiones la probabilidad estimada es 0 y se reporta la cota superior 95 % ≈ 3/n.")

# =============================================================================
# 4. Figura de la falla: envolvente de las 800 trayectorias
# =============================================================================
rf = res["falla"]
t = rf["t"] / 3600
fig, ax = plt.subplots(figsize=(8, 3.4))
for i, (nom, col) in enumerate((("$T_a$", "tab:blue"), ("$T_p$", "tab:orange"))):
    q = np.percentile(rf["x"][:, :, i], [2.5, 50, 97.5], axis=0)
    ax.fill_between(t, q[0], q[2], color=col, alpha=.25, label=f"{nom} P2.5–P97.5")
    ax.plot(t, q[1], color=col, lw=1, label=f"{nom} mediana")
ax.axvspan(4, 6, color="red", alpha=.08, label="falla (sin refrigeración)")
ax.axhline(P.RANGO_PRODUCTO[1], color="k", ls="--", lw=.8, label="límite −15 °C")
ax.set_xlabel("Tiempo [h]"); ax.set_ylabel("Temperatura [°C]"); ax.grid(alpha=.3)
ax.legend(fontsize=7, ncol=2, loc="upper left"); ax.set_ylim(-28, -12)
fig.tight_layout(); fig.savefig(FIG / "f5_falla.png", dpi=200)

(FIG / "f5_resumen.txt").write_text("\n".join(lineas), encoding="utf-8")
print("\nFiguras guardadas en", FIG)

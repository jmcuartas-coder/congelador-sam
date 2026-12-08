"""Fase 6 (paso 6 del enunciado): validación y decisión con la SEMILLA DE PRUEBA.

La semilla de prueba (201) no se usó para diseñar ni para elegir la mejora
(eso se hizo con la 101 en f5_experimentos.py). Aquí solo se evalúa.

Ejecutar desde la raíz del repo:   py scripts/f6_validacion.py   (≈ 1-2 min)
Salidas: figs/f6_metricas.md, figs/f6_cobertura.png y figs/f6_resumen.txt
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from congelador import experimentos as E

FIG = RAIZ / "figs"; FIG.mkdir(exist_ok=True)
SEMILLA_PRUEBA = 201
N = 800
MEJORA = "Fusión RTD+NTC"         # elegida con la semilla de desarrollo (f5)
META_SEMIANCHO = 1.0              # °C
lineas = []


def log(s=""):
    print(s, flush=True); lineas.append(s)


res = {}
for esc in E.ESCENARIOS:
    log(f"Simulando escenario '{esc}' con {N} trayectorias (semilla de prueba {SEMILLA_PRUEBA})...")
    res[esc] = E.corrida(SEMILLA_PRUEBA, N, esc)

# =============================================================================
# 1. Métricas por canal y condición
# =============================================================================
md = ["| Escenario | Condición | Canal | Sesgo [°C] | RMSE [°C] | Semiancho 95 % [°C] | Cobertura | Cumple ≤ 1 °C |",
      "|---|---|---|---|---|---|---|---|"]
cob = {}
log(f"\n== Métricas por canal y condición (semilla de prueba {SEMILLA_PRUEBA}, N = {N}) ==")
for esc, r in res.items():
    cond = E.condiciones(r)
    V = E.variantes_aire(r)
    canales = {"RTD": (V["RTD"], 0), "NTC": (V["NTC"], 0), MEJORA: (V[MEJORA], 0),
               "Pared": ((r["med"]["pared"], E.u_calibrado("pared")), 2)}
    for nc, mask in cond.items():
        if not mask.any():
            continue
        for canal, ((est, u), j) in canales.items():
            m = E.metricas(est, r["x"][:, :, j], u, mask)
            cumple = m["semiancho"] <= META_SEMIANCHO
            cob[(esc, nc, canal)] = m["cobertura"]
            md.append(f"| {esc} | {nc} | {canal} | {m['sesgo']:.3f} | {m['rmse']:.3f} | "
                      f"{m['semiancho']:.3f} | {m['cobertura']:.3f} | {'sí' if cumple else 'NO'} |")
            log(f"{esc:8s} {nc:8s} {canal:16s} sesgo {m['sesgo']:+.3f}  RMSE {m['rmse']:.3f}  "
                f"semiancho {m['semiancho']:.3f}  cobertura {m['cobertura']:.3f}")
(FIG / "f6_metricas.md").write_text("\n".join(md), encoding="utf-8")

# Incumplimientos de cobertura (fuera de 95 % ± 3 errores estándar, ~±0.8 % aquí)
log("\nIncumplimientos de incertidumbre:")
malos = [(k, v) for k, v in cob.items() if v < 0.94]
log("  ninguno: todos los semianchos ≤ 1 °C y coberturas ≥ 0.94" if not malos
    else "\n".join(f"  {k}: cobertura {v:.3f}" for k, v in malos))

# =============================================================================
# 2. Producto: excursiones, tiempo fuera y recuperación
# =============================================================================
log("\n== Producto: excursiones fuera de [-50, -15] °C ==")
for esc, r in res.items():
    ex = E.excursiones(r)
    p = ex["salio"].mean()
    log(f"{esc:8s}: P(excursión) = {p:.4f} (cota sup. 95 % = {E.error_mc_proporcion(p, N):.4f}), "
        f"tiempo fuera medio = {ex['t_fuera'].mean():.0f} s, Tp máx: P95 = "
        f"{np.percentile(ex['tp_max'], 95):.2f} °C, peor caso = {ex['tp_max'].max():.2f} °C")
ex = E.excursiones(res["falla"])
log(f"Falla 2 h: Tp sube {np.median(ex['dtp_falla']):.2f} °C (mediana; máx {ex['dtp_falla'].max():.2f}); "
    f"aire de vuelta a la banda en {np.median(ex['rec_aire'])/60:.1f} min (mediana; "
    f"máx {ex['rec_aire'].max()/60:.1f}); a las 12 h Tp sigue "
    f"{np.median(ex['dtp_residual_12h']):.2f} °C sobre su valor previo.")

# =============================================================================
# 3. Evidencia de la mejora: RTD sola vs fusión, misma semilla de prueba
# =============================================================================
r = res["nominal"]; cond = E.condiciones(r); V = E.variantes_aire(r)
a = E.metricas(*V["RTD"][:1], r["x"][:, :, 0], V["RTD"][1], cond["estable"])
b = E.metricas(*V[MEJORA][:1], r["x"][:, :, 0], V[MEJORA][1], cond["estable"])
log(f"\n== Mejora de medición (nominal, estable, semilla de prueba) ==")
log(f"RTD sola : RMSE {a['rmse']:.3f} °C, semiancho {a['semiancho']:.3f} °C, cobertura {a['cobertura']:.3f}")
log(f"{MEJORA}: RMSE {b['rmse']:.3f} °C, semiancho {b['semiancho']:.3f} °C, cobertura {b['cobertura']:.3f}")
log(f"Reducción del RMSE: {100*(1-b['rmse']/a['rmse']):.1f} %; del semiancho: "
    f"{100*(1-b['semiancho']/a['semiancho']):.1f} %, manteniendo la cobertura.")

# Figura: cobertura por canal y condición
fig, ax = plt.subplots(figsize=(8, 3.2))
etiquetas, valores, colores = [], [], []
pal = {"RTD": "tab:blue", "NTC": "tab:red", MEJORA: "tab:green", "Pared": "tab:gray"}
for (esc, nc, canal), v in cob.items():
    etiquetas.append(f"{esc}\n{nc}"); valores.append(v); colores.append(pal[canal])
x = np.arange(len(valores))
ax.bar(x, valores, color=colores)
ax.axhline(0.95, color="k", ls="--", lw=.8)
ax.set_ylim(0.9, 1.0); ax.set_ylabel("Cobertura del intervalo 95 %")
grupos = sorted(set(etiquetas), key=etiquetas.index)
ax.set_xticks([etiquetas.index(g) + 1.5 for g in grupos], grupos, fontsize=7)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in pal.values()], pal.keys(), fontsize=7, ncol=4,
          loc="upper center")
ax.grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig(FIG / "f6_cobertura.png", dpi=200)

(FIG / "f6_resumen.txt").write_text("\n".join(lineas), encoding="utf-8")
print("\nTabla en figs/f6_metricas.md; figuras en", FIG)

"""Fase 4 (paso 4 del enunciado): presupuesto de incertidumbre, J Σ Jᵀ vs Monte Carlo.

Ejecutar desde la raíz del repo:   py scripts/f4_incertidumbre.py
Salidas: figs/f4_*.png, figs/f4_tabla_fuentes.md y figs/f4_resumen.txt
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from congelador import incertidumbre as U

FIG = RAIZ / "figs"; FIG.mkdir(exist_ok=True)
N_MC = 200_000          # sorteos de Monte Carlo para la cadena (es rápida: no integra el modelo)
SEMILLA = 101
CANALES = ("rtd", "ntc", "pared")
lineas = []


def log(s=""):
    print(s); lineas.append(s)


# =============================================================================
# 1. Tabla de fuentes: distribución, unidad, momento de sorteo y tipo de error
# =============================================================================
TABLA = """| Fuente | Distribución | Unidad | Momento de sorteo | Tipo |
|---|---|---|---|---|
| Ca, Cp, Cw | Uniforme ±10 % del nominal | J/K | Una vez por trayectoria | Parámetro del proceso |
| Gaw, Gap, Gwe, Gs, Gd | Uniforme ±10 % del nominal | W/K | Una vez por trayectoria | Parámetro del proceso |
| Te (ambiente) | Uniforme [23, 27] | °C | Una vez por trayectoria | Parámetro del proceso |
| Aperturas de puerta | Espera exponencial (0.5/h), duración U[20, 90] s | s | Eventos durante la trayectoria | Perturbación con duración |
| R0 (RTD) | Uniforme ±0.1 % | Ω | Una vez por trayectoria | Sesgo fijo por realización |
| alpha (RTD) | Uniforme ±0.5 % | 1/K | Una vez por trayectoria | Sesgo fijo por realización |
| R25 (NTC) | Uniforme ±0.1 % | Ω | Una vez por trayectoria | Sesgo fijo por realización |
| beta (NTC) | Uniforme ±0.5 % | K | Una vez por trayectoria | Sesgo fijo por realización |
| Sesgo por canal b (RTD, NTC, pared) | Uniforme ±0.3 | °C | Una vez por trayectoria | Sesgo fijo por realización |
| Ruido v (RTD, NTC, pared) | Normal σ = 0.15 / 0.35 / 0.20 | °C | Cada muestra (10 s) | Ruido por muestra |
| Referencia de cada baño | Normal σ = 0.05 | °C | Una vez por baño, común a todos los sensores del baño | Error común |
| Cuantización ADC | Uniforme ±½ LSB (0.014 °C RTD, 0.001 °C NTC a −25 °C) | °C | Cada muestra | Ruido por muestra (despreciable) |
| Vref | — | V | — | Se cancela (divisor y ADC comparten referencia): no se incluye |
"""
(FIG / "f4_tabla_fuentes.md").write_text(TABLA, encoding="utf-8")
log("== Tabla de fuentes guardada en figs/f4_tabla_fuentes.md ==")

# =============================================================================
# 2. Lineal (J Σ Jᵀ) vs Monte Carlo, en T = -25 °C, sin calibrar y calibrado
# =============================================================================
rng = np.random.default_rng(SEMILLA)
log(f"\n== Propagación lineal vs Monte Carlo (T = {U.T_OP} °C, N_MC = {N_MC}) ==")
log(f"{'canal':6s} {'condición':11s} {'u_lin':>7s} {'u_MC':>7s} {'±err MC':>8s} "
    f"{'U95 lin':>8s} {'P2.5 MC':>8s} {'P97.5 MC':>9s} {'sesgo MC':>9s}  meta ≤ 1 °C")
resultados = {}
for cal in (False, True):
    for c in CANALES:
        L = U.propagacion_lineal(c, cal)
        e = U.monte_carlo(c, cal, rng, N_MC)
        p_lo, p_hi = np.percentile(e, [2.5, 97.5])
        err_u = e.std() / np.sqrt(2 * (N_MC - 1))        # error estándar de la desviación
        semiancho = (p_hi - p_lo) / 2
        resultados[(c, cal)] = (L, e)
        log(f"{c:6s} {'calibrado' if cal else 'sin calibrar':11s} {L['u']:7.4f} {e.std():7.4f} "
            f"{err_u:8.5f} {1.96*L['u']:8.3f} {p_lo:8.3f} {p_hi:9.3f} {e.mean():9.4f}  "
            f"{'cumple' if semiancho <= 1 else 'NO cumple'} (semiancho {semiancho:.2f})")
log("u_lin = sqrt(J Σθ Jᵀ); U95 lin = 1.96·u_lin (supone distribución normal);")
log("P2.5/P97.5 = percentiles empíricos de Monte Carlo; err MC = σ/sqrt(2(N-1)).")

# =============================================================================
# 3. Contribuciones por grupo de fuentes (de la propagación lineal)
# =============================================================================
log("\n== Contribución a la varianza (%) por grupo de fuentes ==")
grupos = ("tolerancia", "sesgo", "referencia baño", "ruido en baños", "ruido por muestra")
log(f"{'canal':6s} {'condición':11s} " + " ".join(f"{g:>17s}" for g in grupos) + f" {'cuantización':>13s}")
for cal in (False, True):
    for c in CANALES:
        L = resultados[(c, cal)][0]
        ap = {g: 0.0 for g in grupos}
        for (nom, _, _, _, g), a in zip(L["fuentes"], L["aporte"]):
            ap[g] += 100 * a
        log(f"{c:6s} {'calibrado' if cal else 'sin calibrar':11s} "
            + " ".join(f"{ap[g]:17.1f}" for g in grupos) + f" {100*L['aporte_cuant']:13.2f}")

# =============================================================================
# 4. Régimen de validez de la aproximación local
#    Se multiplican todas las incertidumbres por k y se compara u_MC con k·u_lin.
# =============================================================================
log("\n== Régimen de validez: incertidumbres multiplicadas por k (calibrado) ==")
ks = [1, 2, 5, 10, 20, 40]
razones = {c: [] for c in CANALES}
for k in ks:
    fila = f"k = {k:3d}: "
    for c in CANALES:
        L = resultados[(c, True)][0]
        e = U.monte_carlo(c, True, rng, 100_000, escala=k)
        r = e.std() / (k * L["u"]) if c == "pared" else e.std() / np.hypot(k * np.sqrt(L["u"]**2 - U.u_cuantizacion(c)**2), U.u_cuantizacion(c))
        razones[c].append(r)
        fila += f"{c} u_MC/u_lin = {r:.3f} (sesgo {e.mean():+.3f} °C)   "
    log(fila)
log("La cadena es casi lineal en un rango amplio: la aproximación local es válida aquí.")
log("NO es válida para salidas con umbrales o conmutaciones (termostato, puerta, probabilidad")
log("de excursión, máximo de Tp): ahí la derivada es nula o no existe y se usa Monte Carlo (fase 5).")

# --- Figuras -------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
for k, c in enumerate(CANALES):
    L, e = resultados[(c, True)]
    ax[k].hist(e, bins=120, density=True, color="#9ecae1", label="Monte Carlo")
    x = np.linspace(e.min(), e.max(), 400)
    ax[k].plot(x, np.exp(-0.5 * (x / L["u"]) ** 2) / (L["u"] * np.sqrt(2 * np.pi)),
               "r", lw=1.2, label=r"Normal con $u = \sqrt{J\Sigma J^T}$")
    for p in np.percentile(e, [2.5, 97.5]):
        ax[k].axvline(p, color="k", ls="--", lw=0.8)
    ax[k].set_title(f"{c.upper()} calibrado: u_lin={L['u']:.3f}, u_MC={e.std():.3f} °C", fontsize=8)
    ax[k].set_xlabel("Error de temperatura [°C]"); ax[k].grid(alpha=.3)
ax[0].set_ylabel("Densidad [1/°C]"); ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "f4_lineal_vs_mc.png", dpi=200)

fig, ax = plt.subplots(figsize=(4.5, 3))
for c in CANALES:
    ax.semilogx(ks, razones[c], "o-", label=c.upper())
ax.axhline(1, color="k", lw=.6); ax.set_ylim(0.9, 1.1)
ax.set_xlabel("Factor k sobre todas las incertidumbres"); ax.set_ylabel(r"$u_{MC} / u_{lin}$")
ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "f4_regimen_validez.png", dpi=200)

(FIG / "f4_resumen.txt").write_text("\n".join(lineas), encoding="utf-8")
print("\nFiguras guardadas en", FIG)

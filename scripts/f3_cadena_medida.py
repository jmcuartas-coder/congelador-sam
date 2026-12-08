"""Fase 3: cadena de medición por etapas, resolución/saturación, calibración y validación.

Ejecutar desde la raíz del repo:   py scripts/f3_cadena_medida.py
Salidas: figs/f3_*.png y figs/f3_resumen.txt
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from congelador import sensores as S, calibracion as C
from congelador.aleatorio import generadores

FIG = RAIZ / "figs"; FIG.mkdir(exist_ok=True)
SEMILLA = 101          # desarrollo
N = 500                # juegos de sensores (realizaciones)
lineas = []


def log(s=""):
    print(s); lineas.append(s)


def metricas(e):
    """Sesgo medio, desviación, RMSE y máximo |e| de un arreglo de errores [°C]."""
    return e.mean(), e.std(), np.sqrt((e ** 2).mean()), np.abs(e).max()


# =============================================================================
# 1. Resolución y saturación (parámetros nominales)
# =============================================================================
T = np.linspace(-50, 30, 801)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
log("== Resolución y saturación (nominal) ==")
for c, col in (("rtd", "tab:blue"), ("ntc", "tab:red")):
    R = S.r_rtd(T, S.NOMINAL["R0"], S.NOMINAL["alpha"]) if c == "rtd" \
        else S.r_ntc(T, S.NOMINAL["R25"], S.NOMINAL["beta"])
    n = S.adc(R, S.RLIM[c])
    res = S.resolucion(T, c)
    ax[0].plot(T, n, color=col, label=c.upper())
    ax[1].semilogy(T, 1e3 * res, color=col, label=c.upper())
    i25 = np.argmin(np.abs(T + 25))
    log(f"{c.upper()}: códigos en [-50, 30] °C = [{n.min():.0f}, {n.max():.0f}] de [0, {S.NMAX}]; "
        f"resolución {1e3*res.min():.2f}-{1e3*res.max():.2f} mK/LSB "
        f"({1e3*res[i25]:.2f} mK/LSB a -25 °C)")
# ¿A qué temperatura saturaría cada canal?
#   RTD: n = 0 cuando R = 0  ->  T = -1/alpha ;  n = Nmax exige R -> inf (imposible)
#   NTC: n = Nmax cuando R >= Rlim·(Nmax - 0.5)/0.5 ; n = 0 cuando R <= Rlim·0.5/(Nmax+0.5)
R_sat_alto = S.RLIM["ntc"] * (S.NMAX - 0.5) / 0.5
R_sat_bajo = S.RLIM["ntc"] * 0.5 / (S.NMAX + 0.5)
T_sat_frio = S.t_ntc(R_sat_alto, S.NOMINAL["R25"], S.NOMINAL["beta"])
T_sat_cal = S.t_ntc(R_sat_bajo, S.NOMINAL["R25"], S.NOMINAL["beta"])
log(f"Saturación RTD: n = 0 a {-1/S.NOMINAL['alpha']:.1f} °C; n = Nmax nunca (R/(Rlim+R) < 1).")
log(f"Saturación NTC: n = Nmax por debajo de {T_sat_frio:.1f} °C; n = 0 por encima de {T_sat_cal:.1f} °C.")
log("-> Ningún canal satura en el rango de operación; la saturación está implementada con np.clip.")
ax[0].set_xlabel("Temperatura [°C]"); ax[0].set_ylabel("Código ADC n"); ax[0].grid(alpha=.3); ax[0].legend()
ax[1].set_xlabel("Temperatura [°C]"); ax[1].set_ylabel("Resolución [mK/LSB]"); ax[1].grid(alpha=.3, which="both"); ax[1].legend()
fig.tight_layout(); fig.savefig(FIG / "f3_adc_resolucion.png", dpi=200)

# =============================================================================
# 2. Etapas añadidas de una en una (barrido de T conocida, sin calibrar)
# =============================================================================
T_barrido = np.linspace(-45, -5, 41)
Tm = np.broadcast_to(T_barrido, (N, T_barrido.size))
etapas = [  # (nombre, tolerancias, sesgos, adc, ruido)
    ("E0 ideal (R(T) e inversión)", False, False, False, False),
    ("E1 + divisor y ADC 16 bit", False, False, True, False),
    ("E2 + tolerancias R0/alpha/R25/beta", True, False, True, False),
    ("E3 + sesgo por canal", True, True, True, False),
    ("E4 + ruido por muestra", True, True, True, True),
]
log("\n== Error por etapa, sin calibrar (T conocida en [-45, -5] °C, N = %d) ==" % N)
log(f"{'Etapa':38s} {'canal':6s} {'sesgo':>7s} {'std':>7s} {'RMSE':>7s} {'max|e|':>7s}")
tabla_etapas = {}
for nombre, tol, ses, usar_adc, rui in etapas:
    g = generadores(SEMILLA)            # mismas realizaciones en todas las etapas
    s = S.muestrear_sensores(g["sensores"], N, tolerancias=tol, sesgos=ses)
    for c in ("rtd", "ntc", "pared"):
        if c == "pared" and (tol or usar_adc) and not ses:
            continue                    # la pared no tiene ADC ni tolerancias resistivas
        ruido = g["ruido_" + c].normal(0, S.SIGMA[c], Tm.shape) if rui else 0.0
        lect = S.leer(Tm, c, s, ruido, usar_adc=usar_adc)
        e = S.invertir_nominal(lect, c) - Tm
        m = metricas(e); tabla_etapas[(nombre, c)] = m
        log(f"{nombre:38s} {c:6s} {m[0]:7.3f} {m[1]:7.3f} {m[2]:7.3f} {m[3]:7.3f}")

# =============================================================================
# 3. Calibración (-40,-30,-20,-10) y validación (-35,-25,-15) — baños distintos
# =============================================================================
g = generadores(SEMILLA)
s = S.muestrear_sensores(g["sensores"], N)
cal = C.calibrar(C.medir_banos(s, g["calibracion"], C.BANOS_CAL))
val = C.medir_banos(s, g["calibracion"], C.BANOS_VAL)   # baños nuevos: solo para evaluar
Tv = val["T_true"][None, :, None]

log(f"\n== Validación en baños distintos ({C.M_MUESTRAS} muestras/baño, N = {N}) ==")
log(f"{'canal':6s} {'baño':>6s} | {'sin calibrar: sesgo  RMSE':>26s} | {'calibrado: sesgo  RMSE  std(sesgo resid.)':>40s}")
err_sin, err_con = {}, {}
for c in ("rtd", "ntc", "pared"):
    e0 = S.invertir_nominal(val[c], c) - Tv
    e1 = C.aplicar(cal, val[c], c) - Tv
    err_sin[c], err_con[c] = e0, e1
    for j, tb in enumerate(C.BANOS_VAL):
        a0, a1 = e0[:, j], e1[:, j]
        log(f"{c:6s} {tb:6.0f} | {a0.mean():12.3f} {np.sqrt((a0**2).mean()):8.3f}     | "
            f"{a1.mean():12.3f} {np.sqrt((a1**2).mean()):7.3f} {a1.mean(1).std():10.3f}")
log("std(sesgo resid.): dispersión entre realizaciones del error medio por baño, es decir,")
log("el sesgo que queda DESPUÉS de calibrar (lo deja la referencia de los baños y el ruido).")

fig, ax = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for k, c in enumerate(("rtd", "ntc", "pared")):
    datos = [err_sin[c][:, j].ravel() for j in range(3)] + [err_con[c][:, j].ravel() for j in range(3)]
    pos = [1, 2, 3, 5, 6, 7]
    bp = ax[k].boxplot(datos, positions=pos, widths=0.7, showfliers=False, patch_artist=True)
    for p, col in zip(bp["boxes"], ["#f4b6b6"] * 3 + ["#b6d4f4"] * 3):
        p.set_facecolor(col)
    ax[k].set_xticks(pos, [f"{int(t)}" for t in C.BANOS_VAL] * 2)
    ax[k].set_title(f"{c.upper()}  (rojo: sin calibrar, azul: calibrado)", fontsize=8)
    ax[k].set_xlabel("Baño de validación [°C]"); ax[k].grid(alpha=.3); ax[k].axhline(0, color="k", lw=.6)
ax[0].set_ylabel("Error de temperatura [°C]")
fig.tight_layout(); fig.savefig(FIG / "f3_validacion_banos.png", dpi=200)

(FIG / "f3_resumen.txt").write_text("\n".join(lineas), encoding="utf-8")
print("\nFiguras guardadas en", FIG)

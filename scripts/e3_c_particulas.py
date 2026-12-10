"""Examen 3 · Parte C: filtro de partículas bootstrap.

1. Comprobación de un paso: logaritmos y resta del máximo frente a exponenciar directo.
2. Verosimilitudes todas nulas: qué hace el filtro.
3. PF con N = 200 y 1000 frente al KF (mismas señales, mismo modelo, misma Q y R), desarrollo.
4. Diagnóstico: empobrecimiento de la nube en Tp (y prueba de regularización).

Ejecutar desde la raíz:  py scripts/e3_c_particulas.py   (≈ 2 min)
Salidas: figs/e3_c_resumen.txt y figs/e3_c_pf.png
"""
import sys, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from congelador.estimacion import config as C, kalman as KF, particulas as PF              # noqa: E402
from congelador.estimacion.datos import leer_mediciones                                     # noqa: E402
from congelador.estimacion.evaluacion import (leer_verdad, mascara_estable, metricas,       # noqa: E402
                                              metricas_intervalo)

FIG = RAIZ / "figs"; FIG.mkdir(exist_ok=True)
DESARROLLO = [101, 102, 103, 104, 105]
ESCENARIOS = ["nominal", "puerta_oculta", "perdida", "falla"]
lineas = []


def log(s=""):
    print(s, flush=True); lineas.append(s)


# ------------------------------------------------------------ 1. Un paso
log("=== 1. Pesos con logaritmos (N = 1000, nominal 101, k = 0) ===")
rng = np.random.default_rng(0); med = leer_mediciones("nominal", 101)
x0, P0 = C.estado_inicial(med["z"][0])
X = x0 + rng.standard_normal((1000, 3)) @ np.linalg.cholesky(P0).T
for etiqueta, z in [("medición real", med["z"][0]), ("medición absurda (+60 °C)", med["z"][0] + 60)]:
    d2 = np.sum((z - X @ C.H.T) ** 2 / np.diag(C.R), axis=1)
    directo = np.exp(-0.5 * d2)
    logw = -0.5 * d2; logw -= logw.max(); w = np.exp(logw); w /= w.sum()
    log(f"{etiqueta}: suma de verosimilitudes directas = {directo.sum():.3e}"
        f" -> {'NaN al normalizar (subdesbordamiento)' if directo.sum() == 0 else 'normalizable'}")
    log(f"   con log y resta del máximo: suma de pesos = {w.sum():.6f}, N_eff = {1/np.sum(w**2):.1f},"
        f" min d² = {d2.min():.0f}")
log(f"Regla: si min d² > {PF.UMBRAL_D2:.0f} (todas a > 10 σ), la medición se declara no informativa,")
log("se registra como falla numérica y se conservan los pesos (igual que un dato ausente).")

# ------------------------------------------------------------ 2. PF vs KF
log("\n=== 2. PF (N = 200 y 1000) frente al KF, semillas de desarrollo ===")
log("método  escenario      | RMSE  sesgo  semiancho cobertura | N_eff/N  remuestreo  fallas | costo ms/muestra")
for sc in ESCENARIOS:
    filas = {"KF": [], "PF200": [], "PF1000": []}
    for s in DESARROLLO:
        med = leer_mediciones(sc, s); v = leer_verdad(sc, s); mk = mascara_estable(v, sc)
        t0 = time.perf_counter(); rk = KF.filtrar(med); ck = (time.perf_counter() - t0) / len(med["t"])
        tp, h, sb = KF.intervalo_tp(rk)
        m = metricas(tp, h, v["x"][:, 1], mk); m.update(neff=np.nan, rem=np.nan, fal=0, ms=ck * 1e3); filas["KF"].append(m)
        for N in (200, 1000):
            rp = PF.filtrar(med, N, semilla=s); mp, lo, hi = PF.intervalo_tp(rp, sb)
            m = metricas_intervalo(mp, lo, hi, v["x"][:, 1], mk)
            m.update(neff=rp["neff"].mean() / N, rem=rp["remuestreo"].mean(), fal=rp["falla"].sum(), ms=rp["costo_s"] * 1e3)
            filas[f"PF{N}"].append(m)
    for met, L in filas.items():
        a = {k: np.mean([f[k] for f in L]) for k in L[0]}
        log(f"{met:7s} {sc:14s} | {a['rmse']:.3f} {a['sesgo']:+.3f}  {a['semiancho']:.3f}     {a['cobertura']:.3f}"
            f"    | {a['neff']:.2f}     {a['rem']:.2f}        {a['fal']:.0f}     | {a['ms']:.3f}")

# ------------------------------------------------------------ 3. Empobrecimiento
log("\n=== 3. Diagnóstico: diversidad de la nube en Tp (nominal 101, N = 1000) ===")
med = leer_mediciones("nominal", 101); rk = KF.filtrar(med)
rp = PF.filtrar(med, 1000, semilla=101); rr = PF.filtrar(med, 1000, semilla=101, regularizar=True)
for k in (0, 100, 300, 500, 2000, 4320):
    log(f"paso {k:4d} ({k/360:4.1f} h): σ Tp KF = {np.sqrt(rk['P'][k,1,1]):.3f} | PF = {rp['sd_tp'][k]:.4f}"
        f" | PF regularizado = {rr['sd_tp'][k]:.4f} °C")
log("Los pesos casi no dependen de Tp (una muestra de aire casi no informa del producto) y se")
log("remuestrea en ~70 % de los pasos. Como Tp casi no tiene ruido de proceso, cada remuestreo")
log("pierde partículas distintas y en pocas horas todas descienden de unas pocas: la nube de Tp colapsa.")
log("Además, en cada apertura oculta el aire salta ~1 °C por paso, casi ninguna partícula lo explica,")
log("N_eff cae a ≈1 y una sola partícula hereda todo el peso: la nube de Tp se reduce de golpe.")
log("Reponer la covarianza perdida (regularización) no lo evita. El intervalo del PF en Tp queda")
log("dominado por el sesgo de sensores y subestima la incertidumbre del producto.")
(FIG / "e3_c_resumen.txt").write_text("\n".join(lineas), encoding="utf-8")

# ------------------------------------------------------------ Figura
med = leer_mediciones("falla", 101); v = leer_verdad("falla", 101); th = med["t"] / 3600
rk = KF.filtrar(med); tp, h, sb = KF.intervalo_tp(rk)
rp = PF.filtrar(med, 1000, semilla=101); mp, lo, hi = PF.intervalo_tp(rp, sb)
fig, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
axs[0].axvspan(4, 6, color="C1", alpha=0.12)
axs[0].fill_between(th, tp - h, tp + h, color="C0", alpha=0.2, label="KF ± 95 %")
axs[0].fill_between(th, lo, hi, color="C3", alpha=0.3, label="PF 1000 ± 95 %")
axs[0].plot(th, tp, "C0", lw=1, label="KF"); axs[0].plot(th, mp, "C3", lw=1, label="PF 1000")
axs[0].plot(th, v["x"][:, 1], "k", lw=1.5, label="Tp verdadera"); axs[0].set_ylabel("Tp (°C)")
axs[0].legend(fontsize=7, ncol=3); axs[0].set_title("KF y PF bootstrap con las mismas señales · falla, semilla 101")
axs[1].plot(th, rp["neff"] / 1000, lw=0.5, color="C2", label="N_eff / N")
axs[1].axhline(0.5, color="k", ls="--", lw=0.8, label="umbral N/2 (remuestrear)")
axs[1].set_ylabel("N_eff / N"); axs[1].legend(fontsize=7, loc="lower right")
axs[1].text(0.01, 0.9, f"remuestreo en {rp['remuestreo'].mean()*100:.0f} % de los pasos; caídas a ≈0 en aperturas ocultas", fontsize=8, transform=axs[1].transAxes)
axs[2].plot(th, np.sqrt(rk["P"][:, 1, 1]), "C0", label="KF: σ de Tp")
axs[2].plot(th, rp["sd_tp"], "C3", label="PF: dispersión de la nube en Tp")
axs[2].set_yscale("log"); axs[2].set_ylabel("°C"); axs[2].set_xlabel("Tiempo (h)"); axs[2].legend(fontsize=7)
for a in axs: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "e3_c_pf.png", dpi=150)
print("\nListo: figs/e3_c_resumen.txt y figs/e3_c_pf.png")

"""Examen 3 · Parte B: filtro de Kalman lineal.

1. Comprobación de UN paso, término a término (antes de integrar la trayectoria).
2. Canales faltantes: se omiten filas; si faltan todos, solo predicción.
3. Q versión 1 en desarrollo: sesgo de Tp y NIS > 3 (diagnóstico sin usar la verdad).
4. Barrido de sigma_aire con regla fijada ANTES: mínimo RMSE medio con cobertura >= 0.95.
5. Q versión 2 (congelada): métricas de desarrollo, innovaciones y covarianza.

Solo semillas de DESARROLLO (101-105). Las de prueba se evalúan en la Parte D.
Ejecutar desde la raíz:  py scripts/e3_b_kalman.py   (≈ 1 min)
Salidas: figs/e3_b_resumen.txt y figs/e3_b_*.png
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from congelador.estimacion import config as C, kalman as KF                  # noqa: E402
from congelador.estimacion.datos import leer_mediciones                      # noqa: E402
from congelador.estimacion.evaluacion import leer_verdad, mascara_estable, metricas  # noqa: E402

FIG = RAIZ / "figs"; FIG.mkdir(exist_ok=True)
DESARROLLO = [101, 102, 103, 104, 105]
ESCENARIOS = ["nominal", "puerta_oculta", "perdida", "falla"]
lineas = []
np.set_printoptions(precision=4, suppress=True)


def log(s=""):
    print(s, flush=True); lineas.append(s)


def evaluar(sig, escenarios=ESCENARIOS, semillas=DESARROLLO):
    """Métricas medias por escenario (operación estable) para un juego de sigma_w."""
    Q = C.Q(sig); out = {}
    for sc in escenarios:
        filas = []
        for s in semillas:
            med = leer_mediciones(sc, s); v = leer_verdad(sc, s)
            r = KF.filtrar(med, Q); tp, h, _ = KF.intervalo_tp(r)
            m = metricas(tp, h, v["x"][:, 1], mascara_estable(v, sc))
            m["nis"] = float(np.nanmean(r["nis"])); filas.append(m)
        out[sc] = {k: np.mean([f[k] for f in filas]) for k in filas[0]}
    return out


def tabla(res, titulo):
    log(titulo)
    log("escenario      | RMSE  sesgo  semiancho cobertura cumple_meta | NIS medio (ideal 3)")
    for sc, m in res.items():
        log(f"{sc:14s} | {m['rmse']:.3f} {m['sesgo']:+.3f}  {m['semiancho']:.3f}     {m['cobertura']:.3f}"
            f"     {m['cumple_meta']:.3f}     | {m['nis']:.2f}")


# ------------------------------------------------------------ 1. Un paso a mano
log("=== 1. Comprobación de un paso (nominal, semilla 101, k = 1) ===")
med = leer_mediciones("nominal", 101)
modos = KF.matrices_por_modo(); F, Bd = modos[int(med["puerta"][0])]
x0, P0 = C.estado_inicial(med["z"][0])
x_pre, P_pre = KF.predecir(x0, P0, F, Bd, med["u"][0], C.Q())
z = med["z"][1]; Hm, R = C.H, C.R
e = z - Hm @ x_pre; S = Hm @ P_pre @ Hm.T + R
K = np.linalg.solve(S, Hm @ P_pre).T
x_pos = x_pre + K @ e
I_KH = np.eye(3) - K @ Hm
P_jos = I_KH @ P_pre @ I_KH.T + K @ R @ K.T
log(f"x+0  = {x0}\nx-1  = F x+0 + B u0 = {x_pre}\nz1   = {z}\ne1   = z1 - H x-1 = {e}")
log(f"S1 diag = {np.diag(S)}  (= varianza predicha de cada canal)")
log(f"K1 =\n{K}\nx+1  = {x_pos}")
log(f"sqrt(diag P-1) = {np.sqrt(np.diag(P_pre))} -> sqrt(diag P+1) = {np.sqrt(np.diag(P_jos))}")
log(f"Chequeos: |K(solve) - K(inv)| = {np.max(np.abs(K - P_pre @ Hm.T @ np.linalg.inv(S))):.1e} ; "
    f"|Joseph - (I-KH)P-| = {np.max(np.abs(P_jos - I_KH @ P_pre)):.1e} ; "
    f"P+ simétrica: {np.allclose(P_jos, P_jos.T)} ; min autovalor = {np.linalg.eigvalsh(P_jos).min():.2e} > 0")
x_lib, P_lib, *_ = KF.actualizar(x_pre, P_pre, z)
log(f"La función del módulo da lo mismo: {np.allclose(x_lib, x_pos) and np.allclose(P_lib, P_jos)}")

# ------------------------------------------------------------ 2. Datos faltantes
log("\n=== 2. Canales faltantes ===")
_, _, e2, S2, _, ok2 = KF.actualizar(x_pre, P_pre, np.array([z[0], np.nan, z[2]]))
log(f"Sin NTC: se usan {ok2.sum()} canales; S es {S2.shape} (se omitió la fila de la NTC)")
medp = leer_mediciones("perdida", 101); rp = KF.filtrar(medp)
k0 = int(np.where(np.isnan(medp["z"][:, 0]))[0][0]); k1 = int(np.where(np.isnan(medp["z"][:, 0]))[0][-1])
sa = np.sqrt(rp["P"][:, 0, 0]); sp = np.sqrt(rp["P"][:, 1, 1])
log(f"Pérdida de la muestra {k0} a la {k1} (h {medp['t'][k0]/3600:.2f} a {medp['t'][k1]/3600:.2f}): solo predicción")
log(f"  sigma Ta: {sa[k0-1]:.3f} -> {sa[k1]:.3f} °C (crece) -> {sa[k1+1]:.3f} al volver la medición")
log(f"  sigma Tp: {sp[k0-1]:.4f} -> {sp[k1]:.4f} °C (casi no cambia: el producto es lento)")

# ------------------------------------------------------------ 3. Q v1
log("\n=== 3. Q versión 1 (física, sin puerta) en desarrollo ===")
res_v1 = evaluar(C.SIGMA_W_V1)
tabla(res_v1, f"sigma_w = {C.SIGMA_W_V1}")
log("Diagnóstico: NIS medio > 3 => las innovaciones son más grandes de lo que el filtro espera")
log("(se cree más seguro de lo que es). Con la puerta oculta, el calor que entra no está en el")
log("modelo; como Ta y Tw se miden, el único estado libre para explicarlo es Tp, y queda sesgada.")

# ------------------------------------------------------------ 4. Barrido
log("\n=== 4. Barrido de sigma_aire (regla: mínimo RMSE medio con cobertura >= 0.95) ===")
candidatos = [0.06, 0.1, 0.2, 0.3, 0.5, 1.0]
barrido = {}
for sa_ in candidatos:
    sig = dict(C.SIGMA_W_V1, aire=sa_); r = evaluar(sig); barrido[sa_] = r
    rm = np.mean([m["rmse"] for m in r.values()]); cv = min(m["cobertura"] for m in r.values())
    nis = np.mean([m["nis"] for m in r.values()])
    log(f"sigma_aire = {sa_:4.2f} | RMSE medio {rm:.3f} | cobertura mínima {cv:.3f} | NIS medio {nis:.2f}")
validos = [s for s in candidatos if min(m["cobertura"] for m in barrido[s].values()) >= 0.95]
elegido = min(validos, key=lambda s: np.mean([m["rmse"] for m in barrido[s].values()]))
log(f"Elegido: sigma_aire = {elegido} (config congelada: {C.SIGMA_W['aire']}, {C.VERSION_Q})")
assert elegido == C.SIGMA_W["aire"], "Actualizar config.SIGMA_W con el valor elegido"

# ------------------------------------------------------------ 5. Q v2
log("\n=== 5. Q versión 2 (congelada) en desarrollo ===")
tabla(barrido[elegido], f"sigma_w = {C.SIGMA_W}")
log("NIS ≈ 3.3: queda algo > 3 porque RTD y NTC tienen sesgos distintos que el filtro no puede explicar.")
(FIG / "e3_b_resumen.txt").write_text("\n".join(lineas), encoding="utf-8")

# ------------------------------------------------------------ Figuras
peor = max(DESARROLLO, key=lambda s: KF.filtrar(leer_mediciones("puerta_oculta", s), C.Q(C.SIGMA_W_V1))["x"][:, 1].mean()
           - leer_verdad("puerta_oculta", s)["x"][:, 1].mean())
med = leer_mediciones("puerta_oculta", peor); v = leer_verdad("puerta_oculta", peor); th = med["t"] / 3600
fig, ax = plt.subplots(figsize=(9, 3.8))
for sig, col, nom in [(C.SIGMA_W_V1, "C1", "Q v1 (σa = 0.06)"), (C.SIGMA_W, "C0", f"Q v2 (σa = {C.SIGMA_W['aire']})")]:
    r = KF.filtrar(med, C.Q(sig)); tp, h, _ = KF.intervalo_tp(r)
    ax.fill_between(th, tp - h, tp + h, color=col, alpha=0.18); ax.plot(th, tp, color=col, lw=1.4, label=f"KF {nom} ± 95 %")
ax.plot(th, v["x"][:, 1], "k", lw=2, label="Tp verdadero")
ax.set_xlabel("Tiempo (h)"); ax.set_ylabel("Tp (°C)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
ax.set_title(f"Puerta oculta, semilla {peor}: con Q v1 el producto queda sesgado; con Q v2 no")
fig.tight_layout(); fig.savefig(FIG / "e3_b_q_v1_vs_v2.png", dpi=150)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
xs = np.array(candidatos)
axs[0].plot(xs, [np.mean([m["rmse"] for m in barrido[s].values()]) for s in xs], "o-")
axs[0].set_ylabel("RMSE medio de Tp (°C)")
axs[1].plot(xs, [np.mean([m["nis"] for m in barrido[s].values()]) for s in xs], "o-", color="C2")
axs[1].axhline(3, color="k", ls="--", lw=0.8); axs[1].set_ylabel("NIS medio (ideal 3)")
for a in axs:
    a.set_xscale("log"); a.set_xlabel("σ del aire en Q (°C por paso)"); a.axvline(elegido, color="C3", ls=":"); a.grid(alpha=0.3)
fig.suptitle("Barrido de Q en semillas de desarrollo (línea punteada: elegido)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "e3_b_barrido_q.png", dpi=150)

med = leer_mediciones("falla", 101); v = leer_verdad("falla", 101); th = med["t"] / 3600
r = KF.filtrar(med); tp, h, sb = KF.intervalo_tp(r)
fig, axs = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
axs[0].axvspan(4, 6, color="C1", alpha=0.12)
axs[0].plot(th, med["z"][:, 0], ".", ms=1, color="0.6", label="RTD (aire, aproximación ingenua)")
axs[0].fill_between(th, tp - h, tp + h, color="C0", alpha=0.25, label="KF ± 95 %")
axs[0].plot(th, tp, "C0", lw=1.2, label="KF: Tp estimada"); axs[0].plot(th, v["x"][:, 1], "k", lw=1.6, label="Tp verdadera")
axs[0].set_ylabel("°C"); axs[0].legend(fontsize=7, ncol=2, markerscale=6); axs[0].set_ylim(-27, -16)
axs[0].set_title("KF con Q v2 · falla de la hora 4 a la 6 · semilla 101")
ne = r["innov"][:, 0] / np.sqrt(r["S_diag"][:, 0])
axs[1].plot(th, ne, ".", ms=1.2, color="C2"); axs[1].axhline(1.96, color="k", ls="--", lw=0.8); axs[1].axhline(-1.96, color="k", ls="--", lw=0.8)
axs[1].set_ylabel("Innovación RTD / √S"); axs[1].set_ylim(-6, 8)
axs[1].text(0.1, 6.3, f"fuera de ±1.96: {np.mean(np.abs(ne[~np.isnan(ne)]) > 1.96)*100:.1f} % (ideal 5 %)", fontsize=8)
axs[2].plot(th, np.sqrt(r["P"][:, 1, 1]), label="σ de Tp del filtro (√P_pp)")
axs[2].plot(th, sb, label="σ por sesgo fijo de sensores"); axs[2].plot(th, h / 1.96, "k", lw=1, label="σ total")
axs[2].set_yscale("log"); axs[2].set_ylabel("°C"); axs[2].set_xlabel("Tiempo (h)"); axs[2].legend(fontsize=7)
for a in axs: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "e3_b_kf_falla.png", dpi=150)

# Pérdida de mediciones: zoom alrededor de la hora 6
med = leer_mediciones("perdida", 101); v = leer_verdad("perdida", 101); r = KF.filtrar(med)
th = med["t"] / 3600; zona = (th >= 5.7) & (th <= 6.5); falta = np.isnan(med["z"][:, 0])
ta = r["x"][:, 0]; ha = 1.96 * np.sqrt(r["P"][:, 0, 0])
fig, axs = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
for a in axs: a.axvspan(6, 6 + 10 / 60, color="0.85", label="Sin mediciones")
axs[0].plot(th[zona], med["z"][zona, 0], ".", ms=3, color="0.5", label="RTD medida")
axs[0].fill_between(th[zona], (ta - ha)[zona], (ta + ha)[zona], color="C0", alpha=0.25, label="KF: Ta ± 95 %")
axs[0].plot(th[zona], ta[zona], "C0", lw=1.2, label="KF: Ta estimada")
axs[0].plot(th[zona], v["x"][zona, 0], "k", lw=1, label="Ta verdadera")
axs[0].set_ylabel("Aire (°C)"); axs[0].legend(fontsize=7, ncol=3)
axs[0].set_title("Pérdida de todas las mediciones (h 6 a 6:10, semilla 101): el KF solo predice")
axs[1].plot(th[zona], np.sqrt(r["P"][zona, 0, 0]), label="σ de Ta (√P_aa)")
axs[1].plot(th[zona], np.sqrt(r["P"][zona, 1, 1]), label="σ de Tp (√P_pp)")
axs[1].set_ylabel("Desviación (°C)"); axs[1].set_xlabel("Tiempo (h)"); axs[1].legend(fontsize=8)
for a in axs: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "e3_b_perdida.png", dpi=150)
print("\nListo: figs/e3_b_resumen.txt y figuras e3_b_*.png")

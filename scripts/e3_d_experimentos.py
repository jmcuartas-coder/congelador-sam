"""Examen 3 · Parte D: evaluación final con semillas de PRUEBA (201-205).

Todos los parámetros (Q v2, R, x0/P0, N, umbrales) quedaron congelados en las Partes A-C
con semillas de desarrollo. Aquí NO se ajusta nada: solo se mide.

Métodos: KF, PF (N = 200 y 1000) y lectura ingenua de la RTD como si fuera Tp
(intervalo con su ruido y su sesgo: 1.96 * sqrt(0.15² + 0.24²)).
Métricas en operación estable (puerta cerrada >= 10 min, fuera de la falla):
RMSE, sesgo, semiancho, cobertura, fracción con semiancho <= 1 °C.
Alarma en TODAS las muestras: dentro / fuera / indeterminada respecto a [-50, -15] °C.

Ejecutar desde la raíz:  py scripts/e3_d_experimentos.py   (≈ 1 min)
Salidas: figs/e3_d_resumen.txt, figs/e3_d_tabla.csv, figs/e3_d_tabla.tex
"""
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from congelador.estimacion import config as C, kalman as KF, particulas as PF           # noqa: E402
from congelador.estimacion.datos import leer_mediciones                                  # noqa: E402
from congelador.estimacion.evaluacion import (leer_verdad, mascara_estable, metricas,    # noqa: E402
                                              metricas_intervalo, clasificar_alarma)

FIG = RAIZ / "figs"; FIG.mkdir(exist_ok=True)
PRUEBA = [201, 202, 203, 204, 205]
ESCENARIOS = ["nominal", "puerta_oculta", "perdida", "falla"]
METODOS = ["KF", "PF200", "PF1000", "RTD"]
lineas = []


def log(s=""):
    print(s, flush=True); lineas.append(s)


log(f"Configuración congelada: Q {C.VERSION_Q} {C.SIGMA_W} ; R = diag({np.round(C.SIGMA_V**2, 4)})")
filas = []
tp_max = {}
for sc in ESCENARIOS:
    acum = {m: [] for m in METODOS}
    tp_max[sc] = -np.inf
    for s in PRUEBA:
        med = leer_mediciones(sc, s); v = leer_verdad(sc, s); verdad = v["x"][:, 1]
        mk = mascara_estable(v, sc); tp_max[sc] = max(tp_max[sc], verdad.max())
        salidas = {}
        t0 = time.perf_counter(); rk = KF.filtrar(med); ck = (time.perf_counter() - t0) / len(verdad)
        tp, h, sb = KF.intervalo_tp(rk); salidas["KF"] = (tp, tp - h, tp + h, ck, 0)
        for N in (200, 1000):
            rp = PF.filtrar(med, N, semilla=s); mp, lo, hi = PF.intervalo_tp(rp, sb)
            salidas[f"PF{N}"] = (mp, lo, hi, rp["costo_s"], int(rp["falla"].sum()))
        rtd = med["z"][:, 0].copy()
        rtd = np.where(np.isnan(rtd), np.nan, rtd)                     # sin dato: sin estimación
        hr = 1.96 * np.hypot(C.SIGMA_V[0], C.sigma_sesgo()[0])
        salidas["RTD"] = (rtd, rtd - hr, rtd + hr, 0.0, 0)
        for m, (est, lo, hi, costo, fal) in salidas.items():
            ok = ~np.isnan(est)
            r = metricas_intervalo(est, lo, hi, verdad, mk & ok)
            al = clasificar_alarma(lo[ok], hi[ok])
            r.update(falsa=float(np.mean(al == 1)), indet=float(np.mean(al == 2)),
                     costo_ms=costo * 1e3, fallas=fal)
            acum[m].append(r)
    for m in METODOS:
        a = {k: float(np.mean([f[k] for f in acum[m]])) for k in acum[m][0]}
        a["fallas"] = int(sum(f["fallas"] for f in acum[m]))
        filas.append(dict(escenario=sc, metodo=m, **a))

log("\n=== Tabla única (semillas de prueba 201-205, operación estable) ===")
log("escenario      método | RMSE  sesgo  semiancho cobert. ≤1°C | falsa alarma indet. | costo ms fallas")
for f in filas:
    log(f"{f['escenario']:14s} {f['metodo']:6s} | {f['rmse']:.3f} {f['sesgo']:+.3f}  {f['semiancho']:.3f}    "
        f"{f['cobertura']:.3f}  {f['cumple_meta']:.2f} | {f['falsa']*100:6.1f} %   {f['indet']*100:5.1f} % | "
        f"{f['costo_ms']:.3f}   {f['fallas']}")
log("\nTp verdadera máxima por escenario (prueba): " + ", ".join(f"{k} {v:.2f} °C" for k, v in tp_max.items()))
log("Ninguna trayectoria sale de [-50, -15] °C: no hay excursiones reales; toda alarma 'fuera' es")
log("falsa y la demora de detección no aplica.")

import csv                                                                                # noqa: E402
with (FIG / "e3_d_tabla.csv").open("w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(filas[0].keys())); wr.writeheader(); wr.writerows(filas)

nombres = {"nominal": "Nominal", "puerta_oculta": "Puerta oculta", "perdida": "Pérdida", "falla": "Falla"}
met = {"KF": "KF", "PF200": "PF 200", "PF1000": "PF 1000", "RTD": "RTD (ingenua)"}
tex = [r"\begin{tabular}{llcccccc}", r"\hline",
       r"Escenario & Método & RMSE & Sesgo & Semiancho & Cobertura & Indet. & Costo\\",
       r" & & [\gC] & [\gC] & [\gC] & 95\,\% & [\%] & [ms]\\", r"\hline"]
for i, f in enumerate(filas):
    esc = nombres[f["escenario"]] if i % 4 == 0 else ""
    tex.append(f"{esc} & {met[f['metodo']]} & {f['rmse']:.2f} & {f['sesgo']:+.2f} & {f['semiancho']:.2f} & "
               f"{f['cobertura']:.2f} & {f['indet']*100:.1f} & {f['costo_ms']:.2f}\\\\")
    if i % 4 == 3: tex.append(r"\hline")
tex.append(r"\end{tabular}")
(FIG / "e3_d_tabla.tex").write_text("\n".join(tex), encoding="utf-8")
(FIG / "e3_d_resumen.txt").write_text("\n".join(lineas), encoding="utf-8")
print("\nListo: figs/e3_d_resumen.txt, e3_d_tabla.csv y e3_d_tabla.tex")

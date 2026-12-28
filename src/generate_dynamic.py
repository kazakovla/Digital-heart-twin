"""
Набор последовательностей диастолы для временно́й модели (раздел 3.7).

Для каждого сердца -- n расчётов fem_dynamic.simulate с параметрами из латинского
гиперкуба (начальное значение генератора привязано к номеру сердца). В каждом
расчёте 43 состояния: от открытия митрального клапана (0,38 с от начала QRS)
до конца систолы предсердий (0,80 с) с шагом 0,01 с.

Варьируемые параметры (10):
    mu, kf, ks        -- пассивный материал, кПа (как в статическом наборе)
    k_epi, k_base     -- перикардиальные пружины, кПа/мм
    ta0               -- активное напряжение в конце изгнания, кПа
    tau               -- постоянная расслабления, с
    tau_d             -- постоянная демпферов c/k, с
    p_scale           -- масштаб кривой давления ЛЖ (КДД 6,3-12,6 мм рт. ст.)
    rv_ratio          -- p_ПЖ / p_ЛЖ

Физический контроль: объём ЛЖ к концу диастолы больше начального, а прирост за
фазу быстрого наполнения положителен.

Запуск:  python generate_dynamic.py --cases 01 02 ... --n 5
"""
import argparse
import os
import time

import numpy as np
from scipy.stats import qmc

from fem_core import ENDO_LV, ENDO_RV, boundary_edge_loops, cavity_volume_capped
from fem_dynamic import Activation, simulate
from fem_solver import Loading, Material
from generate_dataset import load_geometry

NAMES = ["mu", "kf", "ks", "k_epi", "k_base", "ta0", "tau", "tau_d", "p_scale", "rv_ratio"]
LO = np.array([1.0, 4.0, 1.5, 0.05, 0.8, 15.0, 0.03, 0.01, 0.7, 0.25])
HI = np.array([4.0, 20.0, 8.0, 0.40, 4.0, 45.0, 0.08, 0.05, 1.4, 0.55])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom-dir", default="../data/geom")
    ap.add_argument("--out-dir", default="../data/fea_dyn")
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    for case in a.cases:
        out = os.path.join(a.out_dir, f"dyn_{case}.npz")
        if os.path.exists(out):
            print(f"[{case}] уже посчитано", flush=True)
            continue
        geo, _ = load_geometry(os.path.join(a.geom_dir, f"geom_{case}.npz"))
        lv = geo.faces[geo.face_type == ENDO_LV]
        rv = geo.faces[geo.face_type == ENDO_RV]
        llv, lrv = boundary_edge_loops(lv), boundary_edge_loops(rv)

        def vols(u):
            x = geo.coords + u
            return cavity_volume_capped(x, lv, llv) / 1000.0, cavity_volume_capped(x, rv, lrv) / 1000.0

        rng_seed = 1000 + int(case)
        X = qmc.scale(qmc.LatinHypercube(d=len(NAMES), seed=rng_seed).random(a.n), LO, HI)
        P, U, V, PL, TA, OK = [], [], [], [], [], []
        for i, x in enumerate(X):
            q = dict(zip(NAMES, x))
            t0 = time.perf_counter()
            r = simulate(geo, Material(mu=q["mu"], kf=q["kf"], ks=q["ks"]),
                         Loading(k_epi=q["k_epi"], k_base=q["k_base"]),
                         Activation(ta0=q["ta0"], tau=q["tau"]), tau_d=q["tau_d"],
                         dt=0.01, p_scale=q["p_scale"], rv_ratio=q["rv_ratio"])
            el = time.perf_counter() - t0
            if not r["ok"]:
                print(f"[{case}] #{i} не сошёлся (t={r['fail_t']:.2f}), {el:.0f} с", flush=True)
                continue
            vv = np.array([vols(u) for u in r["u"]])
            i50 = int(np.argmin(np.abs(r["t"] - 0.50)))
            good = vv[-1, 0] > vv[0, 0] and vv[i50, 0] > vv[0, 0]
            print(f"[{case}] #{i} {el:.0f} с, V_ЛЖ {vv[0,0]:.1f} -> {vv[i50,0]:.1f} -> {vv[-1,0]:.1f} мл"
                  f"{'' if good else '  КОНТРОЛЬ НЕ ПРОЙДЕН'}", flush=True)
            if not good:
                continue
            P.append(x); U.append(r["u"].astype(np.float32)); V.append(vv)
            PL.append(r["p_lv"]); TA.append(r["ta"])
        np.savez_compressed(out, params=np.array(P), names=np.array(NAMES), t=np.round(np.arange(0.38, 0.80001, 0.01), 6),
                            u=np.array(U), V=np.array(V), p_lv=np.array(PL), ta=np.array(TA))
        print(f"[{case}] сохранено {len(P)} последовательностей", flush=True)


if __name__ == "__main__":
    main()

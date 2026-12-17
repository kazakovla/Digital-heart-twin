"""Диастола по диаграмме Уиггерса: отклик статического эмулятора на тестовом сердце 10.

Последовательность давлений в ЛЖ и ПЖ задаётся по фазам диастолы диаграммы Уиггерса
(длительность цикла 0,8 с, отсчёт от начала QRS). Для каждого момента времени эмулятор
(квазистатически) рассчитывает поле смещений, по нему -- объём полости ЛЖ. В трёх точках
выполняется контрольный конечно-элементный расчёт.

Запуск (из корня репозитория Digital-heart-twin):
    python <путь>/wiggers_experiment.py --repo . --out wiggers.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=".")
ap.add_argument("--out", default="wiggers.json")
ap.add_argument("--case", default="10")
ap.add_argument("--no-fea", action="store_true")
a = ap.parse_args()
ROOT = Path(a.repo).resolve()
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from fem_core import ENDO_LV, ENDO_RV, boundary_edge_loops, cavity_volume_capped  # noqa: E402
from hss_model import HSSConfig, HeartSimSage  # noqa: E402
from train_hss import load_geometry_cache, make_globals  # noqa: E402

torch.set_num_threads(2)

# ---------------------------------------------------------------- фазы и давления (модель диаграммы)
T_CYCLE = 0.80                     # с, ЧСС 75 уд/мин
PHASES = {                         # начало и конец фазы, с от начала QRS
    "изоволюмическое расслабление": (0.30, 0.38),
    "быстрое наполнение": (0.38, 0.50),
    "диастазис": (0.50, 0.68),
    "систола предсердий": (0.68, 0.80),
}
P_MIN, P_DIAST, P_ED = 4.0, 6.0, 9.0   # мм рт. ст.: минимум, конец диастазиса, конечно-диастолическое
RV_RATIO = 0.45                         # p_ПЖ / p_ЛЖ (ПЖ: КДД около 4 мм рт. ст.)


def p_lv(t):
    if t <= 0.50:
        return P_MIN
    if t <= 0.68:
        return P_MIN + (P_DIAST - P_MIN) * (t - 0.50) / 0.18
    s = min((t - 0.68) / 0.12, 1.0)
    return P_DIAST + (P_ED - P_DIAST) * 0.5 * (1 - np.cos(np.pi * s))


# материал: середины диапазонов обучающего набора (кПа, кПа/мм)
MU, KF, KS, K_EPI, K_BASE = 2.5, 12.0, 4.75, 0.225, 2.4

ckpt = torch.load(ROOT / "results" / "hss_model.pt", map_location="cpu", weights_only=False)
model = HeartSimSage(HSSConfig(**ckpt["cfg"]))
model.load_state_dict(ckpt["state"])
model.eval()
report = json.loads((ROOT / "results" / "hss_metrics.json").read_text(encoding="utf-8"))
g = load_geometry_cache(ROOT / "data" / "geom", a.case, ckpt["cfg"]["k_neighbors"], report["config"]["seed"])
geom = dict(np.load(ROOT / "data" / "geom" / f"geom_{a.case}.npz"))
coords = geom["coords"].astype(float)
faces, ftype = geom["faces"], geom["face_type"]


def volumes(u):
    out = []
    for t in (ENDO_LV, ENDO_RV):
        f = faces[ftype == t]
        out.append(cavity_volume_capped(coords + u, f, boundary_edge_loops(f)) / 1000.0)
    return out


def emulate(p):
    params = torch.tensor([MU, KF, KS, p, RV_RATIO, K_EPI, K_BASE], dtype=torch.float32)
    with torch.inference_mode():
        out = model(g["node_feats"], g["rel"], g["strata"], g["nb_idx"], make_globals(params, g["shape"]))
    return (out.numpy().astype(np.float64) * float(ckpt["u_scale"])) @ np.asarray(g["R"])


v0 = volumes(np.zeros_like(coords))
ts = np.round(np.arange(0.38, 0.8001, 0.01), 3)
rows = []
t0 = time.perf_counter()
for t in ts:
    p = float(p_lv(t))
    v = volumes(emulate(p))
    rows.append({"t": float(t), "p_lv": p, "p_rv": p * RV_RATIO, "V_lv": v[0], "V_rv": v[1]})
t_emu = (time.perf_counter() - t0) / len(ts)

checks = []
if not a.no_fea:
    from fem_solver import Loading, Material, solve
    from generate_dataset import load_geometry
    geo, _ = load_geometry(str(ROOT / "data" / "geom" / f"geom_{a.case}.npz"))
    for p in (P_MIN, P_DIAST, P_ED):
        t1 = time.perf_counter()
        u, info = solve(geo, Material(mu=MU, kf=KF, ks=KS),
                        Loading(p_lv=p, p_rv=p * RV_RATIO, k_epi=K_EPI, k_base=K_BASE), n_steps=3)
        dt = time.perf_counter() - t1
        ue = emulate(p)
        checks.append({"p_lv": p, "V_lv_fea": volumes(u)[0], "V_lv_emu": volumes(ue)[0],
                       "err_rel_l2": float(np.linalg.norm(ue - u) / np.linalg.norm(u)), "fea_s": dt})
        print(checks[-1], flush=True)

res = {"case": a.case, "T_cycle": T_CYCLE, "phases": PHASES, "material": dict(mu=MU, kf=KF, ks=KS, k_epi=K_EPI, k_base=K_BASE),
       "rv_ratio": RV_RATIO, "V0_lv": v0[0], "V0_rv": v0[1], "emu_s_per_state": t_emu, "series": rows, "fea_checks": checks}
Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
dv_early = rows[[r["t"] for r in rows].index(0.5)]["V_lv"] - rows[0]["V_lv"]
dv_late = rows[-1]["V_lv"] - rows[[r["t"] for r in rows].index(0.5)]["V_lv"]
print(f"V0_ЛЖ={v0[0]:.1f} мл; V(4)={rows[0]['V_lv']:.1f}; V(9)={rows[-1]['V_lv']:.1f}; "
      f"прирост за быстрое наполнение {dv_early:.2f} мл, за диастазис и систолу предсердий {dv_late:.2f} мл; "
      f"эмулятор {t_emu:.3f} с/состояние")

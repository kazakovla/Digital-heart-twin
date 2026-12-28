"""Оценка временны́х моделей при одинаковом начале прогноза (таблица 4.4 ВКР).

Все модели с шагом 0,01 с получают истинные состояния 0,38–0,40 с (J = 2) и дальше
прогнозируют по цепочке; так модели с историей и без неё сравниваются на одних и
тех же моментах. Кроме относительной ошибки ‖û(t) − u(t)‖/‖u(t)‖ считается ошибка,
нормированная на среднюю по последовательности норму ‖u‖: в середине диастолы
‖u(t)‖ мало (сердце проходит через конфигурацию КТ), и относительная ошибка там
завышается знаменателем.

Запуск (из src): python analysis/temporal_eval.py k1 k3 k3_oracle k1_seed1 ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from fem_core import ENDO_LV, boundary_edge_loops, cavity_volume_capped  # noqa: E402
from hss_model import HSSConfig, HeartSimSage  # noqa: E402
from train_hss import TEST_CASES, load_geometry_cache  # noqa: E402
from train_temporal import Temporal, load_sequences  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("EVAL_THREADS", "2")))
ROOT = SRC.parent
RES = ROOT / "results" / "temporal"
J = 2
I50 = 12           # 0,50 с
full = {c: load_geometry_cache(ROOT / "data" / "geom", c, 16, 0, 0) for c in TEST_CASES}
test = load_sequences(ROOT / "data" / "fea_dyn", TEST_CASES, full)
geo = {}
for c in TEST_CASES:
    g = np.load(ROOT / "data" / "geom" / f"geom_{c}.npz")
    F = g["faces"][g["face_type"] == ENDO_LV]
    geo[c] = (g["coords"].astype(float), F, boundary_edge_loops(F))

res = json.loads((RES / "eval_aligned.json").read_text(encoding="utf-8")) if (RES / "eval_aligned.json").exists() else {}
for tag in sys.argv[1:]:
    ck = torch.load(RES / f"model_{tag}.pt", map_location="cpu", weights_only=False)
    assert ck["s"] == 1
    M = Temporal(ck["k"], 1, ck["oracle"], {}, 0, 0, ck["u_scale"], ck["du_scale"])
    M.cfg = HSSConfig(**ck["cfg"]); M.net = HeartSimSage(M.cfg); M.net.load_state_dict(ck["state"]); M.net.eval()
    rows, curves = [], []
    for q in test:
        c = full[q["case"]]
        X, F, loops = geo[q["case"]]
        vol = lambda u: cavity_volume_capped(X + u @ c["R"], F, loops) / 1000.0
        U = torch.from_numpy(q["u"]); T = len(U)
        pred = {j: U[j] for j in range(J + 1)}
        with torch.no_grad():
            one_du = []
            for j in range(J, T - 1):
                p1 = M.step(c, M.history(U, j), M.globals_(q, j, c["shape"])).numpy()
                one_du.append(np.linalg.norm(p1 - q["u"][j + 1]) / np.linalg.norm(q["u"][j + 1] - q["u"][j]))
            for j in range(J, T - 1):
                pred[j + 1] = M.step(c, [pred[j - m] for m in range(M.k)], M.globals_(q, j, c["shape"]))
        P = np.stack([pred[i].numpy() for i in range(T)])
        nrm = np.linalg.norm(q["u"].reshape(T, -1), axis=1)
        ae = np.linalg.norm((P - q["u"]).reshape(T, -1), axis=1)
        Vp = np.array([vol(P[i]) for i in range(T)]); Vt = q["V"][:, 0]
        rows.append({"case": q["case"], "i": q["i"], "one_step_du": float(np.mean(one_du)),
                     "roll_rel_mean": float(np.mean(ae[J + 1:] / nrm[J + 1:])), "roll_rel_end": float(ae[-1] / nrm[-1]),
                     "roll_norm_mean": float(np.mean(ae[J + 1:]) / nrm.mean()), "roll_norm_end": float(ae[-1] / nrm.mean()),
                     "dV_early_fea": float(Vt[I50] - Vt[0]), "dV_early_err": float((Vp[I50] - Vp[0]) - (Vt[I50] - Vt[0])),
                     "V_end_err": float(Vp[-1] - Vt[-1])})
        curves.append({"case": q["case"], "i": q["i"], "t": q["t"].tolist(), "rel": (ae / nrm).tolist(),
                       "norm": (ae / nrm.mean()).tolist(), "V_fea": Vt.tolist(), "V_pred": Vp.tolist()})
    s = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("case", "i", "dV_early_err", "V_end_err", "dV_early_fea")}
    e = np.array([r["dV_early_err"] for r in rows]); f = np.array([r["dV_early_fea"] for r in rows])
    s.update({"dV_early_abs": float(np.abs(e).mean()), "dV_early_rel": float(np.mean(np.abs(e) / f)),
              "dV_early_signed": float(e.mean()), "dV_early_n_neg": int((e < 0).sum()),
              "V_end_abs": float(np.mean([abs(r["V_end_err"]) for r in rows])),
              "V_end_signed": float(np.mean([r["V_end_err"] for r in rows]))})
    res[tag] = {"summary": s, "rows": rows, "curves": curves}
    print(tag, {k: round(v * 100, 1) if abs(v) < 5 and "abs" not in k and "signed" not in k and "n_" not in k else round(v, 2) for k, v in s.items()}, flush=True)
    (RES / "eval_aligned.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")

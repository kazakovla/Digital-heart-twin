"""Сравнение шагов Δt при одинаковом наблюдаемом окне (раздел 4.6 ВКР).

Все модели получают одни и те же наблюдённые состояния 0,38–0,46 с (9 состояний),
дальше прогнозируют по цепочке. Ошибка поля сравнивается в общие моменты
0,50, 0,54, …, 0,78 с и отдельно в момент 0,78 с (последний общий для всех шагов);
прирост объёма ЛЖ -- от 0,46 до 0,78 с.
Запуск (из src): python analysis/temporal_same_window.py k3 k3_s2 k3_s4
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

torch.set_num_threads(2)
ROOT = SRC.parent
RES = ROOT / "results" / "temporal"
J_OBS = 8                      # последнее наблюдённое состояние: 0,46 с
full = {c: load_geometry_cache(ROOT / "data" / "geom", c, 16, 0, 0) for c in TEST_CASES}
test = load_sequences(ROOT / "data" / "fea_dyn", TEST_CASES, full)
common = [12, 16, 20, 24, 28, 32, 36, 40]
END = 40
out = {}
for tag in sys.argv[1:]:
    ck = torch.load(RES / f"model_{tag}.pt", map_location="cpu", weights_only=False)
    M = Temporal(ck["k"], ck["s"], ck["oracle"], {}, 0, 0, ck["u_scale"], ck["du_scale"])
    M.cfg = HSSConfig(**ck["cfg"]); M.net = HeartSimSage(M.cfg); M.net.load_state_dict(ck["state"]); M.net.eval()
    s = M.s
    rows = []
    for q in test:
        c = full[q["case"]]
        g = np.load(ROOT / "data" / "geom" / f"geom_{q['case']}.npz")
        X, F = g["coords"].astype(float), g["faces"][g["face_type"] == ENDO_LV]
        loops = boundary_edge_loops(F)
        vol = lambda u: cavity_volume_capped(X + u @ c["R"], F, loops) / 1000.0
        U = torch.from_numpy(q["u"])
        pred = {j: U[j] for j in range(J_OBS + 1)}
        j = J_OBS
        with torch.no_grad():
            while j + s < len(U):
                pred[j + s] = M.step(c, [pred[j - m * s] for m in range(M.k)], M.globals_(q, j, c["shape"]))
                j += s
        e = lambda i: float(np.linalg.norm(pred[i].numpy() - q["u"][i]) / np.linalg.norm(q["u"][i]))
        dv_f = q["V"][END, 0] - q["V"][J_OBS, 0]
        dv_p = vol(pred[END].numpy()) - vol(pred[J_OBS].numpy())
        rows.append({"err_common": float(np.mean([e(i) for i in common])), "err_end": e(END),
                     "dV_rel": float(abs(dv_p - dv_f) / dv_f)})
    out[tag] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out[tag]["n_pred_steps"] = (END - J_OBS) // s
    print(tag, {k: round(v * 100, 1) if k != "n_pred_steps" else v for k, v in out[tag].items()}, flush=True)
(RES / "same_window.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

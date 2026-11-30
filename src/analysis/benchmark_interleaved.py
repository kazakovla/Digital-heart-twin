"""
Попеременный замер КЭА и эмулятора (раздел 4.2 ВКР). Время на облачной
машине нестабильно (до 2 раз между замерами), поэтому в каждом раунде
выполняется один расчёт КЭА и 10 прогонов эмулятора на той же сетке, и
ускорение вычисляется по раунду. Итог -- медиана и размах по раундам.
Запуск из src/:  python analysis/benchmark_interleaved.py [случай] [раундов]
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import train_hss as T
from generate_dataset import load_geometry
from fem_solver import solve, Material, Loading
from hss_model import HSSConfig, HeartSimSage
case = sys.argv[1] if len(sys.argv) > 1 else "10"
n_rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
st = torch.load(ROOT / "results" / "hss_model.pt", map_location="cpu")
m = HeartSimSage(HSSConfig(**st["cfg"])); m.load_state_dict(st["state"]); m.eval()
t0 = time.perf_counter()
c = T.load_geometry_cache(ROOT / "data" / "geom", case, 16, 0, 0)
t_prep = time.perf_counter() - t0
geo, _ = load_geometry(str(ROOT / "data" / "geom" / f"geom_{case}.npz"))
fea = np.load(ROOT / "data" / "fea" / f"fea_{case}.npz")
rounds = []
with torch.no_grad():
    for r in range(n_rounds):
        p = fea["params"][(3 * r) % len(fea["params"])]
        g = T.make_globals(torch.from_numpy(p), c["shape"])
        for _ in range(3):
            m(c["node_feats"], c["rel"], c["strata"], c["nb_idx"], g)
        te = []
        for _ in range(10):
            t = time.perf_counter(); m(c["node_feats"], c["rel"], c["strata"], c["nb_idx"], g); te.append(time.perf_counter() - t)
        mu, kf, ks, plv, pr, ke, kb = p
        t = time.perf_counter()
        solve(geo, Material(mu=mu, kf=kf, ks=ks), Loading(p_lv=plv, p_rv=plv * pr, k_epi=ke, k_base=kb), n_steps=3)
        tf = time.perf_counter() - t
        rounds.append({"emulator_s": float(np.median(te)), "fea_s": tf, "speedup": tf / float(np.median(te))})
        print(r, rounds[-1], flush=True)
sp = np.array([x["speedup"] for x in rounds])
out = {"case": case, "n_nodes": int(c["n_nodes"]), "prep_s": t_prep, "torch_threads": torch.get_num_threads(),
       "rounds": rounds, "speedup_median": float(np.median(sp)), "speedup_min": float(sp.min()), "speedup_max": float(sp.max()),
       "emulator_s_median": float(np.median([x["emulator_s"] for x in rounds])),
       "fea_s_median": float(np.median([x["fea_s"] for x in rounds]))}
(ROOT / "results" / f"benchmark_interleaved_{case}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
print({k: v for k, v in out.items() if k != "rounds"})

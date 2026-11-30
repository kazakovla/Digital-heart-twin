"""
Замер быстродействия КЭА и эмулятора на полных сетках тестовых сердец.

Запускать на свободном процессоре (без параллельных вычислений). Для каждого
тестового сердца: КЭА -- по три расчёта с параметрами из набора данных
(медиана времени), эмулятор -- медиана 20 прогонов после прогрева,
подготовка графа (оси, поля Лапласа, окрестности, дескриптор формы) --
отдельно. Число потоков одинаково для КЭА и эмулятора.

Запуск из каталога src/:  python analysis/benchmark_speed.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import train_hss as T  # noqa: E402
from generate_dataset import load_geometry  # noqa: E402
from fem_solver import solve, Material, Loading  # noqa: E402
from hss_model import HSSConfig, HeartSimSage  # noqa: E402


def main():
    res = json.loads((ROOT / "results" / "hss_metrics.json").read_text("utf-8"))
    cfg_run = res["config"]
    state = torch.load(ROOT / "results" / "hss_model.pt", map_location="cpu")
    out = {"torch_threads": torch.get_num_threads(), "cases": {}}
    model = None
    for case in T.TEST_CASES:
        # подготовка графа
        t0 = time.perf_counter()
        c = T.load_geometry_cache(ROOT / "data" / "geom", case, cfg_run["k_neighbors"],
                                  cfg_run["seed"], 0)
        t_prep = time.perf_counter() - t0
        fea = np.load(ROOT / "data" / "fea" / f"fea_{case}.npz")
        if model is None:
            model = HeartSimSage(HSSConfig(**state["cfg"]))
            model.load_state_dict(state["state"])
            model.eval()
        # эмулятор
        times = []
        with torch.no_grad():
            g = T.make_globals(torch.from_numpy(fea["params"][0]), c["shape"])
            for _ in range(3):
                model(c["node_feats"], c["rel"], c["strata"], c["nb_idx"], g)
            for k in range(20):
                g = T.make_globals(torch.from_numpy(fea["params"][k % len(fea["params"])]), c["shape"])
                t0 = time.perf_counter()
                model(c["node_feats"], c["rel"], c["strata"], c["nb_idx"], g)
                times.append(time.perf_counter() - t0)
        t_emu = float(np.median(times))
        # КЭА
        geo, _ = load_geometry(str(ROOT / "data" / "geom" / f"geom_{case}.npz"))
        tf = []
        for k in (0, 5, 10):
            mu, kf, ks, plv, pr, ke, kb = fea["params"][k]
            t0 = time.perf_counter()
            solve(geo, Material(mu=mu, kf=kf, ks=ks),
                  Loading(p_lv=plv, p_rv=plv * pr, k_epi=ke, k_base=kb), n_steps=3)
            tf.append(time.perf_counter() - t0)
        t_fea = float(np.median(tf))
        out["cases"][case] = {"n_nodes": int(c["n_nodes"]), "prep_s": t_prep, "emulator_s": t_emu,
                              "emulator_s_iqr": [float(np.percentile(times, 25)), float(np.percentile(times, 75))],
                              "fea_s": t_fea, "fea_s_all": tf, "speedup": t_fea / t_emu}
        print(case, out["cases"][case], flush=True)
    (ROOT / "results" / "benchmark_speed.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()

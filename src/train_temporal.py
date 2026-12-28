"""
Временна́я графовая модель диастолы (раздел 3.7 ВКР).

Постановка: параметры ткани (жёсткость, активное напряжение, постоянная
расслабления, демпфирование) модели НЕ сообщаются. Модель получает наблюдённую
историю из k состояний u_j, u_{j-s}, ..., u_{j-(k-1)s} и давление и по ним
прогнозирует приращение u_{j+s} - u_j. Прогноз на весь цикл строится по цепочке
(авторегрессия): первые (k-1)s+1 состояний считаются наблюдёнными, дальше модель
питается собственными прогнозами.

Кодировщик -- тот же графовый блок, что и в статическом эмуляторе (hss_model.py):
стратифицированные окрестности, внимание, FiLM. Признаки узла: волокна, поля
Лапласа, координаты (как раньше) + история смещений. Глобальный контекст:
давление в ЛЖ сейчас и на следующем шаге, время от начала QRS, шаг Δt, форма.
Ключ --oracle добавляет истинные параметры ткани (верхняя граница точности).

Запуск:  python train_temporal.py --history 3 --stride 1 --tag k3
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fnn

from hss_model import HSSConfig, HeartSimSage
from train_hss import TEST_CASES, TRAIN_CASES, VAL_CASES, load_geometry_cache

ROOT = Path(__file__).resolve().parents[1]
P_REF = 10.0      # мм рт. ст., нормировка давления
T0 = 0.38         # с, начало расчёта (открытие митрального клапана)


def load_sequences(dyn_dir: Path, cases, cache):
    out = []
    for case in cases:
        f = dyn_dir / f"dyn_{case}.npz"
        if not f.exists() or case not in cache:
            continue
        d = np.load(f)
        c = cache[case]
        for i in range(len(d["params"])):
            u = d["u"][i][:, c["node_ids"]].astype(np.float64) @ c["R"].T     # (T,N,3), анатомические оси
            out.append({"case": case, "i": i, "params": d["params"][i].astype(np.float32),
                        "t": d["t"].astype(np.float32), "p": d["p_lv"][i].astype(np.float32),
                        "u": u.astype(np.float32), "V": d["V"][i]})
    return out


class Temporal:
    def __init__(self, k, s, oracle, cfg_kw, d_node_static, d_shape, u_scale, du_scale, p_log_lo=None):
        self.k, self.s, self.oracle = k, s, oracle
        self.u_scale, self.du_scale = u_scale, du_scale
        d_global = 4 + d_shape + (20 if oracle else 0)
        self.cfg = HSSConfig(d_node=d_node_static + 3 * k, d_global=d_global, **cfg_kw)
        self.net = HeartSimSage(self.cfg)

    def globals_(self, seq, j, shape):
        s = self.s
        g = [seq["p"][j] / P_REF, seq["p"][j + s] / P_REF, (seq["t"][j] - T0) / 0.42, 0.01 * s / 0.04]
        g = torch.tensor(g, dtype=torch.float32)
        parts = [g, shape]
        if self.oracle:
            pr = torch.from_numpy(seq["params"])
            parts += [torch.log(pr), pr]
        return torch.cat(parts)

    def step(self, c, hist, g):
        """hist: список k тензоров (N,3) в мм (новейший первым); возвращает u_{j+s} (N,3) мм."""
        h = torch.cat([c["node_feats"]] + [x / self.u_scale for x in hist], dim=1)
        du = self.net(h, c["rel"], c["strata"], c["nb_idx"], g) * self.du_scale
        return hist[0] + du

    def history(self, U, j):
        """Истинная история из массива U (T,N,3) для момента j."""
        return [U[j - m * self.s] for m in range(self.k)]

    @torch.no_grad()
    def rollout(self, c, seq):
        U = torch.from_numpy(seq["u"])
        T = len(U)
        j0 = (self.k - 1) * self.s
        pred = {j: U[j] for j in range(j0 + 1)}
        j = j0
        while j + self.s < T:
            hist = [pred[j - m * self.s] for m in range(self.k)]
            pred[j + self.s] = self.step(c, hist, self.globals_(seq, j, c["shape"]))
            j += self.s
        idx = sorted(pred)
        return idx, torch.stack([pred[i] for i in idx]).numpy()


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dyn-dir", default=str(ROOT / "data" / "fea_dyn"))
    ap.add_argument("--geom-dir", default=str(ROOT / "data" / "geom"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "temporal"))
    ap.add_argument("--history", type=int, default=3)
    ap.add_argument("--stride", type=int, default=1, help="шаг Δt в единицах 0,01 с")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--noise", type=float, default=0.01, help="шум истории (в долях u_scale)")
    ap.add_argument("--n-nodes", type=int, default=2500)
    ap.add_argument("--n-subset", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="k3")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(a.threads)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gdir, ddir = Path(a.geom_dir), Path(a.dyn_dir)

    cache = {c: load_geometry_cache(gdir, c, 16, 0, a.n_nodes) for c in TRAIN_CASES + VAL_CASES}
    train = load_sequences(ddir, TRAIN_CASES, cache)
    val = load_sequences(ddir, VAL_CASES, cache)
    s, k = a.stride, a.history
    j0 = (k - 1) * s
    pairs = [(n, j) for n, q in enumerate(train) for j in range(j0, len(q["u"]) - s)]
    u_scale = float(np.concatenate([q["u"].reshape(-1) for q in train]).std())
    du_scale = float(np.concatenate([(q["u"][s:] - q["u"][:-s]).reshape(-1) for q in train]).std())
    c0 = cache[TRAIN_CASES[0]]
    M = Temporal(k, s, a.oracle, dict(d_hidden=a.hidden, n_layers=a.layers, n_heads=4, k_neighbors=16),
                 c0["node_feats"].shape[1], len(c0["shape"]), u_scale, du_scale)
    n_par = sum(p.numel() for p in M.net.parameters())
    print(f"[{a.tag}] k={k} s={s} oracle={a.oracle}: последовательностей {len(train)}/{len(val)}, "
          f"переходов {len(pairs)}, параметров {n_par}", flush=True)

    opt = torch.optim.AdamW(M.net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)

    def val_rollout():
        M.net.eval()
        e = []
        for q in val:
            idx, P = M.rollout(cache[q["case"]], q)
            e.append(np.mean([rel(P[m], q["u"][i]) for m, i in enumerate(idx) if i > j0]))
        M.net.train()
        return float(np.mean(e))

    best, best_state, hist_log, t0 = 1e9, None, [], time.time()
    run = 0.0
    for it in range(1, a.steps + 1):
        n, j = pairs[rng.integers(len(pairs))]
        q, c = train[n], cache[train[n]["case"]]
        U = torch.from_numpy(q["u"])
        hist = [x + a.noise * u_scale * torch.randn_like(x) for x in M.history(U, j)]
        pred_du = (M.step(c, hist, M.globals_(q, j, c["shape"])) - hist[0]) / du_scale
        tgt_du = (U[j + s] - hist[0]) / du_scale
        sel = torch.randperm(len(U[0]))[:a.n_subset]
        loss = Fnn.smooth_l1_loss(pred_du[sel], tgt_du[sel], beta=0.1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(M.net.parameters(), 1.0)
        opt.step()
        sched.step()
        run += loss.item()
        if it % 500 == 0:
            vr = val_rollout()
            hist_log.append({"step": it, "loss": run / 500, "val_rollout": vr})
            print(f"[{a.tag}] шаг {it} loss {run / 500:.4f} val rollout {vr * 100:.2f}% {time.time() - t0:.0f} с", flush=True)
            run = 0.0
            if vr < best:
                best, best_state = vr, {kk: v.clone() for kk, v in M.net.state_dict().items()}
    M.net.load_state_dict(best_state)
    train_time = time.time() - t0
    torch.save({"state": best_state, "cfg": M.cfg.__dict__, "k": k, "s": s, "oracle": a.oracle,
                "u_scale": u_scale, "du_scale": du_scale}, out_dir / f"model_{a.tag}.pt")

    # ---------------- проверка на полных сетках тестовых сердец ----------------
    from fem_core import ENDO_LV, boundary_edge_loops, cavity_volume_capped
    full = {c: load_geometry_cache(gdir, c, 16, 0, 0) for c in TEST_CASES}
    test = load_sequences(ddir, TEST_CASES, full)
    M.net.eval()
    rows, curves = [], []
    for q in test:
        c = full[q["case"]]
        geom = np.load(gdir / f"geom_{q['case']}.npz")
        X, F = geom["coords"].astype(float), geom["faces"][geom["face_type"] == ENDO_LV]
        loops = boundary_edge_loops(F)
        vol = lambda u_anat: cavity_volume_capped(X + u_anat @ c["R"], F, loops) / 1000.0
        U = torch.from_numpy(q["u"])
        with torch.no_grad():   # один шаг по истинной истории
            P1 = [M.step(c, M.history(U, j), M.globals_(q, j, c["shape"])).numpy() for j in range(j0, len(U) - s)]
        one = [rel(p1, q["u"][j + s]) for p1, j in zip(P1, range(j0, len(U) - s))]
        one_du = [rel(p1 - q["u"][j], q["u"][j + s] - q["u"][j]) for p1, j in zip(P1, range(j0, len(U) - s))]
        persist = float(np.mean([rel(q["u"][j0], q["u"][i]) for i in range(j0 + 1, len(U))]))
        t1 = time.time()
        idx, P = M.rollout(c, q)
        t_roll = time.time() - t1
        err_t = [rel(P[m], q["u"][i]) for m, i in enumerate(idx)]
        Vp = [vol(P[m]) for m in range(len(idx))]
        Vt = [float(q["V"][i, 0]) for i in idx]
        ts = [float(q["t"][i]) for i in idx]
        i50 = int(np.argmin(np.abs(np.array(ts) - 0.50)))
        rows.append({"case": q["case"], "i": q["i"], "one_step": float(np.mean(one)), "one_step_du": float(np.mean(one_du)), "persistence": persist,
                     "rollout_mean": float(np.mean([e for m, e in enumerate(err_t) if idx[m] > j0])),
                     "rollout_end": err_t[-1], "dV_early_fea": Vt[i50] - Vt[0], "dV_early_pred": Vp[i50] - Vp[0],
                     "V_end_fea": Vt[-1], "V_end_pred": Vp[-1], "rollout_s": t_roll})
        curves.append({"case": q["case"], "i": q["i"], "t": ts, "V_fea": Vt, "V_pred": Vp, "err_t": err_t})
        print(f"[{a.tag}] тест {q['case']}#{q['i']}: шаг {rows[-1]['one_step'] * 100:.2f}% (приращение {rows[-1]['one_step_du'] * 100:.1f}%), "
              f"цепочка {rows[-1]['rollout_mean'] * 100:.2f}% (конец {err_t[-1] * 100:.2f}%), "
              f"ΔV раннее {Vt[i50] - Vt[0]:.1f}/{Vp[i50] - Vp[0]:.1f} мл", flush=True)
    summ = {k2: float(np.mean([r[k2] for r in rows])) for k2 in rows[0] if k2 not in ("case", "i")}
    res = {"tag": a.tag, "config": vars(a), "n_params": n_par, "u_scale": u_scale, "du_scale": du_scale,
           "n_train_seq": len(train), "n_test_seq": len(test), "train_time_s": train_time, "best_val_rollout": best,
           "test_mean": summ, "test": rows, "curves": curves, "log": hist_log}
    (out_dir / f"metrics_{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{a.tag}] ИТОГ: шаг {summ['one_step'] * 100:.2f}%, цепочка {summ['rollout_mean'] * 100:.2f}%, "
          f"конец {summ['rollout_end'] * 100:.2f}%, время обучения {train_time / 60:.0f} мин", flush=True)


if __name__ == "__main__":
    main()

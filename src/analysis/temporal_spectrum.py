"""Собственные числа оператора перехода: КЭА и временна́я модель (раздел 4.7 ВКР).

Линеаризация отображения "состояние на шаге j -> состояние на шаге j+s" около
состояния из тестовой последовательности.

КЭА (неявная схема Эйлера, (3.15)):  du_{n+1}/du_n = (K_t + K_k + C/Δt)^{-1} C/Δt.
Матрица демпфирования C ненулевая только в узлах эпикарда и основания, поэтому
собственные числа вещественные и лежат в [0, 1): каждое -- затухающая мода
с постоянной времени τ = −Δt / ln λ.

Модель (3.17) с историей из k состояний: оператор сопровождения
    [v_0, …, v_{k−1}] -> [J_0 v_0 + … + J_{k−1} v_{k−1}, v_0, …, v_{k−2}],
где J_m = ∂û_{j+s}/∂û_{j−ms} вычисляются через производные по направлению (torch.func.jvp).
|λ| < 1 -- прогноз по цепочке устойчив; заметные мнимые части -- колебательные
составляющие, которых в эталоне нет.

Запуск (из src):  python analysis/temporal_spectrum.py --tag k3 --case 10 --seq 0 --times 0.45 0.70
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from fem_dynamic import Activation, _forces  # noqa: E402
from fem_solver import Loading, _assembly_index, external_forces  # noqa: E402
from fem_solver import Material  # noqa: E402
from generate_dataset import load_geometry  # noqa: E402
from train_hss import load_geometry_cache  # noqa: E402
from train_temporal import Temporal, load_sequences  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="k3")
ap.add_argument("--case", default="10")
ap.add_argument("--seq", type=int, default=0)
ap.add_argument("--times", type=float, nargs="+", default=[0.45, 0.70])
ap.add_argument("--n-eig", type=int, default=6)
ap.add_argument("--dyn-dir", default=str(SRC.parent / "data" / "fea_dyn"))
ap.add_argument("--res-dir", default=str(SRC.parent / "results" / "temporal"))
a = ap.parse_args()
torch.set_num_threads(2)

ck = torch.load(Path(a.res_dir) / f"model_{a.tag}.pt", map_location="cpu", weights_only=False)
k, s = ck["k"], ck["s"]
c = load_geometry_cache(SRC.parent / "data" / "geom", a.case, 16, 0, 0)
q = [x for x in load_sequences(Path(a.dyn_dir), [a.case], {a.case: c}) if x["i"] == a.seq][0]
M = Temporal(k, s, ck["oracle"], {}, 0, 0, ck["u_scale"], ck["du_scale"])
from hss_model import HSSConfig, HeartSimSage  # noqa: E402
M.cfg = HSSConfig(**ck["cfg"])
M.net = HeartSimSage(M.cfg)
M.net.load_state_dict(ck["state"])
M.net.eval()
for p_ in M.net.parameters():
    p_.requires_grad_(False)

geo, _ = load_geometry(str(SRC.parent / "data" / "geom" / f"geom_{a.case}.npz"))
names = list(np.load(Path(a.dyn_dir) / f"dyn_{a.case}.npz")["names"])
par = dict(zip(names, q["params"].astype(float)))
mat = Material(mu=par["mu"], kf=par["kf"], ks=par["ks"])
act = Activation(ta0=par["ta0"], tau=par["tau"])
_, k_diag = external_forces(geo, Loading(k_epi=par["k_epi"], k_base=par["k_base"]))
c_diag = k_diag * par["tau_d"]
idx = _assembly_index(geo.elements)
R = np.asarray(c["R"])
dt = 0.01 * s

out = {"tag": a.tag, "case": a.case, "seq": a.seq, "k": k, "s": s, "params": par, "points": []}
for t in a.times:
    j = int(np.argmin(np.abs(q["t"] - t)))
    j = max(j, (k - 1) * s)
    # --- КЭА
    u_mesh = q["u"][j].astype(float) @ R                       # обратно в оси сетки
    _, K = _forces(geo, u_mesh, mat, act.ta(float(q["t"][j + s])), idx, True)
    Cd = np.repeat(c_diag / dt, 3)
    A = (K + sp.diags(np.repeat(k_diag, 3)) + sp.diags(Cd)).tocsc()
    lu = spla.splu(A)
    op = spla.LinearOperator(A.shape, matvec=lambda v: lu.solve(Cd * v), dtype=np.float64)
    lam_fem = spla.eigs(op, k=a.n_eig, which="LM", return_eigenvectors=False, tol=1e-6)
    lam_fem = lam_fem[np.argsort(-np.abs(lam_fem))]

    # --- модель (оператор сопровождения)
    U = torch.from_numpy(q["u"])
    hist0 = M.history(U, j)
    g = M.globals_(q, j, c["shape"])
    N = hist0[0].shape[0]

    def f(*h):
        return M.step(c, list(h), g)

    def matvec(v):
        v = torch.from_numpy(np.asarray(v, dtype=np.float32).reshape(k, N, 3))
        _, jv = torch.func.jvp(f, tuple(hist0), tuple(v[m] for m in range(k)))
        return np.concatenate([jv.reshape(-1).numpy()] + [v[m].reshape(-1).numpy() for m in range(k - 1)]).astype(np.float64)

    opm = spla.LinearOperator((k * N * 3, k * N * 3), matvec=matvec, dtype=np.float64)
    lam_mod = spla.eigs(opm, k=a.n_eig, which="LM", return_eigenvectors=False, tol=1e-4, maxiter=3000)
    lam_mod = lam_mod[np.argsort(-np.abs(lam_mod))]

    def tau_ms(l):
        m = np.abs(l)
        return float(-dt / np.log(m) * 1000) if 0 < m < 1 else None

    pt = {"t": float(q["t"][j]),
          "fem": [{"re": float(l.real), "im": float(l.imag), "abs": float(abs(l)), "tau_ms": tau_ms(l)} for l in lam_fem],
          "model": [{"re": float(l.real), "im": float(l.imag), "abs": float(abs(l)), "tau_ms": tau_ms(l)} for l in lam_mod]}
    out["points"].append(pt)
    print(f"t={pt['t']:.2f}")
    print("  КЭА:   ", "  ".join(f"{l.real:.4f}{l.imag:+.4f}i" for l in lam_fem))
    print("  модель:", "  ".join(f"{l.real:.4f}{l.imag:+.4f}i" for l in lam_mod), flush=True)

Path(a.res_dir, f"spectrum_{a.tag}_{a.case}_{a.seq}.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

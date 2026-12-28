"""
Диастола во времени: пассивный миокард + спадающее активное напряжение
+ перикардиальные демпферы (эталон для временно́й модели, раздел 3.7).

К пассивной постановке fem_solver.py добавлены два элемента.

1. Активное напряжение вдоль волокон (второй тензор Пиолы-Кирхгофа)
       S_act = Ta(t) f0 (x) f0,     P_act = Ta(t) F f0 (x) f0,
   которое после систолы спадает экспоненциально (расслабление миокарда):
       Ta(t) = Ta0 * exp(-(t - t_ES) / tau).
   Пока Ta велико, сердце сжато; по мере расслабления оно наполняется даже
   при почти постоянном давлении -- это раннее (быстрое) наполнение.

2. Демпферы на эпикарде и базе (перикард, ср. Pfaller et al., 2019):
       t0 = -k u - c du/dt,   c = k * tau_d.
   Время дискретизируется неявной схемой Эйлера, поэтому состояние на шаге
   зависит от предыдущего и решение действительно имеет "память".

Отсчёт времени -- от начала комплекса QRS (ЭКГ как часы цикла), фазы
диастолы и давление -- как в analysis/wiggers_experiment.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from fem_core import BASE, EPI, face_areas_normals
from fem_solver import (Geometry, Loading, Material, _assembly_index,
                        _energy_stress_tangent, _sparse_solve, external_forces)

T_CYCLE = 0.80
T_ES = 0.30          # конец изгнания (начало изоволюмического расслабления), с
T_MO = 0.38          # открытие митрального клапана: начало расчёта, с


@dataclass
class Activation:
    """Активное напряжение: Ta0 (кПа) в момент T_ES и постоянная спада tau (с)."""
    ta0: float = 8.0
    tau: float = 0.05

    def ta(self, t: float) -> float:
        return self.ta0 * np.exp(-max(t - T_ES, 0.0) / self.tau)


def p_lv_wiggers(t: float, p_min=4.0, p_diast=6.0, p_ed=9.0) -> float:
    """Давление в ЛЖ (мм рт. ст.) по фазам диастолы: как в wiggers_experiment.py."""
    if t <= 0.50:
        return p_min
    if t <= 0.68:
        return p_min + (p_diast - p_min) * (t - 0.50) / 0.18
    s = min((t - 0.68) / 0.12, 1.0)
    return p_diast + (p_ed - p_diast) * 0.5 * (1 - np.cos(np.pi * s))


def _forces(geo: Geometry, u, mat: Material, ta: float, idx, want_tangent=True):
    F = np.eye(3)[None, ...] + np.einsum("eai,eaJ->eiJ", u[geo.elements], geo.gradN)
    _, P, A = _energy_stress_tangent(F, geo.f0, geo.s0, mat, want_tangent)
    if ta != 0.0:
        Ff = np.einsum("eij,ej->ei", F, geo.f0)
        P = P + ta * np.einsum("ei,ej->eij", Ff, geo.f0)
        if want_tangent:
            A = A + ta * np.einsum("ik,eJ,eL->eiJkL", np.eye(3), geo.f0, geo.f0)
    fe = np.einsum("eiJ,eaJ,e->eai", P, geo.gradN, geo.vol)
    f_int = np.zeros_like(u)
    np.add.at(f_int, geo.elements.ravel(), fe.reshape(-1, 3))
    if not want_tangent:
        return f_int, None
    ke = np.einsum("eiJkL,eaJ,ebL,e->eaibk", A, geo.gradN, geo.gradN, geo.vol).reshape(-1, 12, 12)
    _, rows, cols = idx
    K = sp.csr_matrix((ke.ravel(), (rows, cols)), shape=(u.size, u.size))
    return f_int, K


def _newton(geo, u0, mat, ta, f_ext, k_diag, c_diag, u_prev, dt, idx, tol=1e-7, max_newton=25):
    """Равновесие на шаге: f_int(u) + k u + (c/dt)(u - u_prev) = f_ext."""
    n = len(u0)
    u = u0.copy()
    kc = k_diag + (c_diag / dt if dt else 0.0)
    K_bc = sp.diags(np.repeat(kc, 3))
    scale = max(np.linalg.norm(f_ext), 1e-12)

    def resid(v, f_int):
        r = f_int + k_diag[:, None] * v - f_ext
        if dt:
            r = r + (c_diag / dt)[:, None] * (v - u_prev)
        return r.ravel()

    for it in range(max_newton):
        f_int, K = _forces(geo, u, mat, ta, idx, True)
        R = resid(u, f_int)
        rn = np.linalg.norm(R)
        if rn / scale < tol:
            return u, it, True
        du = _sparse_solve(K + K_bc, -R).reshape(n, 3)
        alpha = 1.0
        for _ in range(12):
            ut = u + alpha * du
            ft, _ = _forces(geo, ut, mat, ta, idx, False)
            if np.linalg.norm(resid(ut, ft)) < rn or alpha < 1e-3:
                break
            alpha *= 0.5
        u = ut
    f_int, _ = _forces(geo, u, mat, ta, idx, False)
    return u, max_newton, np.linalg.norm(resid(u, f_int)) / scale < 1e-4


def simulate(geo: Geometry, mat: Material, load: Loading, act: Activation,
             tau_d: float = 0.03, dt: float = 0.01, p_scale: float = 1.0,
             rv_ratio: float = 0.45, t_start: float = T_MO, t_end: float = T_CYCLE,
             n_ramp: int = 4, verbose: bool = False):
    """
    Расчёт диастолы от открытия митрального клапана до конца систолы предсердий.

    Начальное состояние -- равновесие при p(t_start) и Ta(t_start) без скоростей
    (нагружение в n_ramp шагов). Затем неявные шаги dt.
    p_scale масштабирует кривую давления ЛЖ (p_min, p_diast, p_ED).
    Возвращает dict: t (T,), p_lv (T,), ta (T,), u (T,N,3), info.
    """
    n = len(geo.coords)
    idx = _assembly_index(geo.elements)
    base_load = Loading(p_lv=1.0, p_rv=rv_ratio, k_epi=load.k_epi, k_base=load.k_base)
    f_unit, k_diag = external_forces(geo, base_load)        # силы при p_lv = 1 мм рт. ст.
    c_diag = k_diag * tau_d

    ts = np.round(np.arange(t_start, t_end + 1e-9, dt), 6)
    p_of = lambda t: p_scale * p_lv_wiggers(t)

    # начальное равновесие
    u = np.zeros((n, 3))
    iters = 0
    for s in range(1, n_ramp + 1):
        lam = s / n_ramp
        u, it, ok = _newton(geo, u, mat, lam * act.ta(t_start), lam * p_of(t_start) * f_unit,
                            k_diag, c_diag, u, 0.0, idx)
        iters += it
        if not ok:
            return {"ok": False, "fail_t": float(t_start), "iters": iters}

    U = [u.copy()]
    for t in ts[1:]:
        u_prev = U[-1]
        u, it, ok = _newton(geo, u_prev, mat, act.ta(t), p_of(t) * f_unit,
                            k_diag, c_diag, u_prev, dt, idx)
        iters += it
        if verbose:
            print(f"  t={t:.3f} p={p_of(t):.2f} Ta={act.ta(t):.2f} it={it}", flush=True)
        if not ok:
            return {"ok": False, "fail_t": float(t), "iters": iters}
        U.append(u.copy())

    U = np.stack(U)
    return {"ok": True, "t": ts, "p_lv": np.array([p_of(t) for t in ts]),
            "ta": np.array([act.ta(t) for t in ts]), "u": U, "iters": iters}

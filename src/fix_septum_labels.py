"""
Исправление разметки правожелудочковой поверхности межжелудочковой перегородки.

Проблема (обнаружена 25.11.2026). В prepare_meshes.py эндокард определялся
правилом rho < 0.5 (трансмуральная координата UVC). В UVC перегородка
относится к левому желудочку, и её поверхность, обращённая в полость ПЖ,
является для ЛЖ «внешней»: rho ~ 0.97. Поэтому эта поверхность (27–34 %
площади эндокарда ПЖ) размечалась как эпикард: в КЭ-расчётах на неё
действовала упругая опора Робена вместо давления ПЖ.

Исправление. Грань, размеченная как эпикард, переносится в эндокард ПЖ,
если луч из её центра по внешней нормали первым пересекает грань эндокарда
ПЖ (то есть грань «смотрит» в полость ПЖ). Результат сглаживается по
смежности граней: изолированные грани возвращаются, а грани, окружённые
перегородкой с двух и более сторон, присоединяются к ней.

Функция check_boundary_labels используется как автоматический контроль:
после исправления ни одна эпикардиальная грань не должна смотреть в полость
ПЖ или ЛЖ.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

EPI, ENDO_LV, ENDO_RV, BASE = 0, 1, 2, 3


def face_geometry(coords: np.ndarray, faces: np.ndarray):
    v0, v1, v2 = coords[faces[:, 0]], coords[faces[:, 1]], coords[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(n, axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return v0, v1, v2, n, area, (v0 + v1 + v2) / 3.0


def first_hit(orig, dirs, v0, v1, v2, tmax=80.0, eps=1e-9, chunk=200):
    """Индекс первой грани, пересечённой лучом (Мёллер–Трумбор); -1 -- нет."""
    e1, e2 = v1 - v0, v2 - v0
    idx = np.full(len(orig), -1)
    dist = np.full(len(orig), np.inf)
    for s in range(0, len(orig), chunk):
        o, d = orig[s:s + chunk, None, :], dirs[s:s + chunk, None, :]
        p = np.cross(d, e2[None])
        det = (e1[None] * p).sum(-1)
        ok = np.abs(det) > eps
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - v0[None]
        u = (tv * p).sum(-1) * inv
        q = np.cross(tv, e1[None])
        v = (d * q).sum(-1) * inv
        t = (e2[None] * q).sum(-1) * inv
        m = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-3) & (t < tmax)
        T = np.where(m, t, np.inf)
        j = T.argmin(1)
        tt = T[np.arange(len(j)), j]
        idx[s:s + chunk] = np.where(np.isfinite(tt), j, -1)
        dist[s:s + chunk] = tt
    return idx, dist


def face_adjacency(faces: np.ndarray) -> list[np.ndarray]:
    """Соседи грани по общему ребру."""
    edges = {}
    for f, tri in enumerate(faces):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((tri[a], tri[b])))
            edges.setdefault(key, []).append(f)
    nb = [[] for _ in range(len(faces))]
    for fs in edges.values():
        for f in fs:
            nb[f].extend(g for g in fs if g != f)
    return [np.asarray(x, dtype=np.int64) for x in nb]


def facing_type(coords, faces, face_type):
    """Тип грани, в которую упирается луч по внешней нормали каждой грани."""
    v0, v1, v2, n, area, c = face_geometry(coords, faces)
    j, _ = first_hit(c + 1e-3 * n, n, v0, v1, v2)
    hit = np.where(j >= 0, face_type[np.maximum(j, 0)], -1)
    return hit, area


def reclassify_rv_septum(coords, faces, face_type, n_smooth=3):
    """Возвращает исправленный face_type и сводку изменений."""
    ft = face_type.copy()
    hit, area = facing_type(coords, faces, ft)
    sept = (ft == EPI) & (hit == ENDO_RV)
    nb = face_adjacency(faces)
    cand = ft == EPI
    for _ in range(n_smooth):
        cnt = np.array([sept[x].sum() for x in nb])
        add = cand & ~sept & (cnt >= 2)
        drop = sept & (cnt == 0)
        if not add.any() and not drop.any():
            break
        sept = (sept | add) & ~drop
    ft[sept] = ENDO_RV
    info = {
        "faces_moved": int(sept.sum()),
        "area_moved_mm2": float(area[sept].sum()),
        "rv_endo_area_before_mm2": float(area[face_type == ENDO_RV].sum()),
        "rv_endo_area_after_mm2": float(area[ft == ENDO_RV].sum()),
    }
    return ft, info


def harmonize_cavity_labels(faces, face_type, n_iter=5):
    """
    Согласование разметки эндокарда по связности поверхности полостей.

    1) Грани эндокарда (ЛЖ и ПЖ) разбиваются на связные по рёбрам компоненты;
       каждой компоненте присваивается тип, преобладающий в ней по числу граней.
       Так устраняются островки «ПЖ» внутри полости ЛЖ и наоборот, возникающие
       на стыках при разметке по координате V.
    2) Грани эпикарда, у которых не менее двух соседей -- грани
       эндокарда одного типа, присоединяются к этому эндокарду (заполнение
       одиночных «дыр» внутри полостей). Повторяется до стабилизации.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ft = face_type.copy()
    nb = face_adjacency(faces)
    changed = 0
    for _ in range(n_iter):
        before = ft.copy()
        endo = np.where((ft == ENDO_LV) | (ft == ENDO_RV))[0]
        pos = -np.ones(len(ft), dtype=np.int64)
        pos[endo] = np.arange(len(endo))
        r, c = [], []
        for f in endo:
            for g in nb[f]:
                if pos[g] >= 0:
                    r.append(pos[f]); c.append(pos[g])
        A = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(endo), len(endo)))
        _, lab = connected_components(A, directed=False)
        for comp in np.unique(lab):
            members = endo[lab == comp]
            n_lv = (ft[members] == ENDO_LV).sum()
            ft[members] = ENDO_LV if n_lv * 2 >= len(members) else ENDO_RV
        for f in np.where(ft == EPI)[0]:
            t = ft[nb[f]]
            for k in (ENDO_LV, ENDO_RV):
                if (t == k).sum() >= 2:
                    ft[f] = k
                    break
        if np.array_equal(ft, before):
            break
        changed += int((ft != before).sum())
    return ft, changed


def check_boundary_labels(coords, faces, face_type, tol=0.01):
    """
    Контроль разметки: доля площади эпикарда, «смотрящей» в полости ЛЖ или ПЖ.
    Возвращает (пройдено, доля).
    """
    hit, area = facing_type(coords, faces, face_type)
    epi = face_type == EPI
    bad = epi & ((hit == ENDO_RV) | (hit == ENDO_LV))
    frac = float(area[bad].sum() / area[epi].sum())
    return frac <= tol, frac


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--geom-dir", default=str(Path(__file__).resolve().parents[1] / "data" / "geom"))
    args = ap.parse_args()
    for path in sorted(Path(args.geom_dir).glob("geom_*.npz")):
        d = dict(np.load(path))
        coords = d["coords"].astype(np.float64)
        ok0, f0 = check_boundary_labels(coords, d["faces"], d["face_type"])
        new_ft, info = reclassify_rv_septum(coords, d["faces"], d["face_type"])
        new_ft, n_harm = harmonize_cavity_labels(d["faces"], new_ft)
        info["harmonized"] = n_harm
        ok1, f1 = check_boundary_labels(coords, d["faces"], new_ft)
        print(f"{path.stem}: перенесено граней {info['faces_moved']} "
              f"({info['area_moved_mm2']:.0f} мм2, +{info['area_moved_mm2'] / info['rv_endo_area_before_mm2'] * 100:.0f} % "
              f"к эндокарду ПЖ), согласовано граней {info['harmonized']}; эпикард, смотрящий в полости: {f0 * 100:.1f} % -> {f1 * 100:.2f} % "
              f"[{'OK' if ok1 else 'ОШИБКА'}]")
        if not ok1:
            raise SystemExit(f"{path.stem}: контроль разметки не пройден")
        d["face_type"] = new_ft.astype(d["face_type"].dtype)
        np.savez_compressed(path, **d)


if __name__ == "__main__":
    main()

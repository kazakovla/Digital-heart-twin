"""
Вычислительный слой веб-приложения.

Связывает Django с вычислительным ядром репозитория (каталог src/): тем же
кодом, которым готовился набор данных и обучался эмулятор. Это гарантирует,
что признаки графа, поворот в анатомические оси и нормировка в приложении
в точности совпадают с использованными при обучении и тестировании (гл. 3-4).

Функции:
  inspect_geometry     -- проверка загруженной сетки, контроль разметки границ,
                          объёмы полостей в ненагруженном состоянии;
  prepare_graph        -- граф и признаки эмулятора (с кэшем на диске и в памяти);
  run_emulator         -- поле смещений, рассчитанное эмулятором;
  run_fea              -- контрольный конечно-элементный расчёт;
  compare_fields       -- метрики ошибки эмулятора относительно КЭА;
  cavity_volumes_ml    -- объёмы полостей ЛЖ и ПЖ для деформированной сетки;
  surface_payload      -- данные поверхности для трёхмерной визуализации.
"""
from __future__ import annotations

import sys
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
from django.conf import settings

SRC = Path(settings.TWIN["SRC_DIR"])
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch  # noqa: E402

import train_hss as T  # noqa: E402
from fem_core import (BASE, ENDO_LV, ENDO_RV, EPI,  # noqa: E402
                      boundary_edge_loops, cavity_volume_capped)
from hss_model import HSSConfig, HeartSimSage  # noqa: E402

REQUIRED_KEYS = ("coords", "elements", "f0", "s0", "faces", "face_type",
                 "uvc_z", "is_lv_node")
FACE_TYPES = {EPI: "эпикард", ENDO_LV: "эндокард ЛЖ", ENDO_RV: "эндокард ПЖ", BASE: "основание"}

_lock = threading.Lock()          # один расчёт эмулятора/КЭА одновременно
_graph_mem: "OrderedDict[int, dict]" = OrderedDict()
_GRAPH_MEM_SIZE = 4
_warm: list = []                  # прогрев модели выполнен


class GeometryError(ValueError):
    """Сетка не соответствует формату или не прошла контроль."""


# ---------------------------------------------------------------------------
# модель эмулятора
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_model():
    """Загружает обученный эмулятор (results/hss_model.pt) один раз на процесс."""
    path = Path(settings.TWIN["MODEL_PATH"])
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл весов эмулятора: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = HeartSimSage(HSSConfig(**state["cfg"]))
    model.load_state_dict(state["state"])
    model.eval()
    return model, float(state["u_scale"]), dict(state["cfg"])


def model_info() -> dict:
    model, u_scale, cfg = load_model()
    return {"n_params": model.n_params(), "u_scale_mm": u_scale,
            "d_hidden": cfg["d_hidden"], "n_layers": cfg["n_layers"],
            "k_neighbors": cfg["k_neighbors"], "path": str(settings.TWIN["MODEL_PATH"])}


# ---------------------------------------------------------------------------
# геометрия
# ---------------------------------------------------------------------------
def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def inspect_geometry(path, auto_fix: bool = False) -> dict:
    """
    Проверяет файл сетки и возвращает сведения для модели Geometry.

    Контроль: наличие полей, согласованность размеров, наличие всех четырёх
    типов границ, разметка границ (доля эпикарда, «смотрящего» в полость,
    по лучевому тесту, см. src/fix_septum_labels.py). При auto_fix=True
    разметка исправляется тем же алгоритмом, что в версии 3 набора данных,
    и файл перезаписывается.
    """
    try:
        d = load_npz(path)
    except Exception as exc:  # повреждённый архив, не .npz и т. п.
        raise GeometryError(f"Файл не читается как архив NumPy (.npz): {exc}") from exc
    missing = [k for k in REQUIRED_KEYS if k not in d]
    if missing:
        raise GeometryError("В файле нет обязательных полей: " + ", ".join(missing))

    coords, elements, faces = d["coords"], d["elements"], d["faces"]
    n = len(coords)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise GeometryError("coords должен иметь размер (N, 3)")
    if elements.ndim != 2 or elements.shape[1] != 4:
        raise GeometryError("elements должен иметь размер (E, 4): линейные тетраэдры")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(d["face_type"]) != len(faces):
        raise GeometryError("faces (F, 3) и face_type (F) не согласованы")
    if len(d["f0"]) != len(elements) or len(d["s0"]) != len(elements):
        raise GeometryError("f0, s0 должны быть заданы на элементах (E, 3)")
    if len(d["uvc_z"]) != n or len(d["is_lv_node"]) != n:
        raise GeometryError("uvc_z, is_lv_node должны быть заданы в узлах (N)")
    if elements.min() < 0 or elements.max() >= n or faces.min() < 0 or faces.max() >= n:
        raise GeometryError("Индексы узлов в elements/faces выходят за пределы coords")
    present = set(np.unique(d["face_type"]).tolist())
    absent = [FACE_TYPES[t] for t in FACE_TYPES if t not in present]
    if absent:
        raise GeometryError("Нет граней типа: " + ", ".join(absent))

    from fix_septum_labels import (check_boundary_labels, harmonize_cavity_labels,
                                   reclassify_rv_septum)
    c64 = coords.astype(np.float64)
    ok, frac = check_boundary_labels(c64, faces, d["face_type"])
    fixed = False
    if not ok and auto_fix:
        ft, _ = reclassify_rv_septum(c64, faces, d["face_type"])
        ft, _ = harmonize_cavity_labels(faces, ft)
        ok, frac = check_boundary_labels(c64, faces, ft)
        d["face_type"] = ft.astype(d["face_type"].dtype)
        with open(path, "wb") as fh:            # тот же файл, исправленная разметка
            np.savez_compressed(fh, **d)
        fixed = True

    v_lv, v_rv = cavity_volumes_ml(c64, faces, d["face_type"])
    return {"n_nodes": n, "n_elements": len(elements), "n_faces": len(faces),
            "labels_ok": bool(ok), "epi_facing_frac": float(frac),
            "v_lv0_ml": v_lv, "v_rv0_ml": v_rv, "fixed": fixed}


def cavity_volumes_ml(coords, faces, face_type) -> tuple[float, float]:
    """Объёмы полостей ЛЖ и ПЖ, мл (крышки на клапанных отверстиях)."""
    out = []
    for t in (ENDO_LV, ENDO_RV):
        f = faces[face_type == t]
        out.append(cavity_volume_capped(coords, f, _loops(f.tobytes(), f)) / 1000.0)
    return out[0], out[1]


_loop_cache: dict = {}


def _loops(key: bytes, faces):
    if key not in _loop_cache:
        if len(_loop_cache) > 32:
            _loop_cache.clear()
        _loop_cache[key] = boundary_edge_loops(faces)
    return _loop_cache[key]


# ---------------------------------------------------------------------------
# граф и признаки эмулятора
# ---------------------------------------------------------------------------
def _graph_cache_path(geometry) -> Path:
    return Path(settings.MEDIA_ROOT) / "cache" / f"graph_{geometry.pk}.pt"


def prepare_graph(geometry) -> tuple[dict, float]:
    """
    Граф эмулятора для полной сетки: поля Лапласа--Дирихле, стратифицированные
    окрестности, признаки формы, поворот в анатомические оси.

    Вычисляется функцией train_hss.load_geometry_cache -- той же, что при
    обучении и тестировании. Результат хранится в памяти процесса и в файле
    media/cache/graph_<id>.pt. Возвращает (граф, время подготовки в секундах;
    0 -- если граф взят из кэша).
    """
    if geometry.pk in _graph_mem:
        _graph_mem.move_to_end(geometry.pk)
        return _graph_mem[geometry.pk], 0.0
    path = _graph_cache_path(geometry)
    t_prep = 0.0
    if path.exists():
        g = torch.load(path, map_location="cpu", weights_only=False)
    else:
        _, _, cfg = load_model()
        src = Path(geometry.file.path)          # media/geom/geom_<код>.npz
        case = src.stem.replace("geom_", "", 1)
        t0 = time.perf_counter()
        g = T.load_geometry_cache(src.parent, case, cfg["k_neighbors"], 0, 0)
        t_prep = time.perf_counter() - t0
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(g, path)
    _graph_mem[geometry.pk] = g
    while len(_graph_mem) > _GRAPH_MEM_SIZE:
        _graph_mem.popitem(last=False)
    return g, t_prep


def drop_graph_cache(geometry) -> None:
    _graph_mem.pop(geometry.pk, None)
    _graph_cache_path(geometry).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# расчёты
# ---------------------------------------------------------------------------
def run_emulator(geometry, params) -> tuple[np.ndarray, float]:
    """
    Поле смещений (N, 3), мм, в системе координат исходной сетки и время
    прямого прохода сети, с (без подготовки графа).
    """
    model, u_scale, _ = load_model()
    g, _ = prepare_graph(geometry)
    p = torch.tensor(np.asarray(params, dtype=np.float32))
    with _lock, torch.no_grad():
        glob = T.make_globals(p, g["shape"])
        if not _warm:                       # первый проход в процессе -- прогрев
            model(g["node_feats"], g["rel"], g["strata"], g["nb_idx"], glob)
            _warm.append(True)
        t0 = time.perf_counter()
        out = model(g["node_feats"], g["rel"], g["strata"], g["nb_idx"], glob)
        dt = time.perf_counter() - t0
    u_anat = out.numpy().astype(np.float64) * u_scale
    return u_anat @ np.asarray(g["R"]), dt           # из анатомических осей в исходные


def run_fea(geometry, params) -> tuple[np.ndarray, float, dict]:
    """Контрольный КЭА с теми же настройками, что при подготовке набора данных."""
    from generate_dataset import load_geometry
    from fem_solver import Loading, Material, solve

    geo, _ = load_geometry(geometry.file.path)
    mu, kf, ks, p_lv, p_ratio, k_epi, k_base = [float(x) for x in params]
    with _lock:
        t0 = time.perf_counter()
        u, info = solve(geo, Material(mu=mu, kf=kf, ks=ks),
                        Loading(p_lv=p_lv, p_rv=p_lv * p_ratio, k_epi=k_epi, k_base=k_base),
                        n_steps=settings.TWIN["FEA_STEPS"])
        dt = time.perf_counter() - t0
    return u, dt, info


def compare_fields(u_pred: np.ndarray, u_ref: np.ndarray) -> dict:
    """Метрики главы 4: δ, средняя и p95 ошибка в узле."""
    e = np.linalg.norm(u_pred - u_ref, axis=1)
    return {"err_rel_l2": float(np.linalg.norm(u_pred - u_ref) / max(np.linalg.norm(u_ref), 1e-12)),
            "err_node_mean_mm": float(e.mean()),
            "err_node_p95_mm": float(np.percentile(e, 95))}


def field_stats(geom: dict, u: np.ndarray, v0: tuple[float, float]) -> dict:
    """max и среднее |u|, изменение объёмов полостей, %."""
    v_lv, v_rv = cavity_volumes_ml(geom["coords"].astype(np.float64) + u,
                                   geom["faces"], geom["face_type"])
    mag = np.linalg.norm(u, axis=1)
    return {"u_max_mm": float(mag.max()), "u_mean_mm": float(mag.mean()),
            "dv_lv": 100.0 * (v_lv / v0[0] - 1.0), "dv_rv": 100.0 * (v_rv / v0[1] - 1.0),
            "v_lv_ml": v_lv, "v_rv_ml": v_rv}


# ---------------------------------------------------------------------------
# визуализация
# ---------------------------------------------------------------------------
def surface_payload(geom: dict, fields: dict[str, np.ndarray]) -> dict:
    """
    Поверхность сетки для браузера: только узлы граней поверхности, с
    перенумерацией. Координаты и поля переводятся в анатомические оси сердца
    (z -- длинная ось «верхушка -> основание», x -- направление ЛЖ -> ПЖ),
    чтобы сердца всех пациентов отображались одинаково ориентированными, а
    поперечный срез по z давал короткую ось. fields -- узловые векторные поля
    (смещения эмулятора, КЭА, ошибка), передаются на тех же узлах.
    """
    faces, ftype = geom["faces"], geom["face_type"]
    coords = geom["coords"].astype(np.float64)
    R = T.anatomical_frame(coords, geom["uvc_z"].astype(np.float64), geom["is_lv_node"])
    used = np.unique(faces)
    remap = -np.ones(len(coords), dtype=np.int64)
    remap[used] = np.arange(len(used))
    xyz = (coords[used] - coords[used].mean(axis=0)) @ R.T
    r = lambda a, k=3: np.round(a, k).ravel().tolist()   # noqa: E731
    return {
        "coords": r(xyz, 2),
        "faces": remap[faces].ravel().tolist(),
        "face_type": ftype.astype(int).tolist(),
        "face_type_names": {int(k): v for k, v in FACE_TYPES.items()},
        "fields": {name: r(u[used] @ R.T) for name, u in fields.items() if u is not None},
    }


def save_field(fileobj_field, name: str, u: np.ndarray) -> None:
    """Сохраняет поле смещений в FileField модели как .npy (float32)."""
    import io

    from django.core.files.base import ContentFile
    buf = io.BytesIO()
    np.save(buf, u.astype(np.float32))
    fileobj_field.save(name, ContentFile(buf.getvalue()), save=False)


def load_field(fileobj_field):
    if not fileobj_field:
        return None
    with fileobj_field.open("rb") as f:
        return np.load(f).astype(np.float64)

"""Проверка касательного оператора с активным членом (раздел 3.7 ВКР).

Сравнивает K·v с центральной конечной разностью внутренних сил вдоль случайного
направления v для сердца 10 при малом гладком поле смещений.
Ожидаемое относительное расхождение ~1e-9 и меньше (шаг 1e-7).
Запуск (из src): python analysis/check_dynamic_tangent.py
"""
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from fem_dynamic import _assembly_index, _forces  # noqa: E402
from fem_solver import Material  # noqa: E402
from generate_dataset import load_geometry  # noqa: E402

geo, _ = load_geometry(str(SRC.parent / "data" / "geom" / "geom_10.npz"))
idx = _assembly_index(geo.elements)
rng = np.random.default_rng(0)
u = rng.normal(scale=0.02, size=geo.coords.shape)
v = rng.normal(size=u.shape)
for mat, ta in ((Material(mu=2.5, kf=12, ks=4.75), 0.0), (Material(mu=2.5, kf=12, ks=4.75), 7.0)):
    _, K = _forces(geo, u, mat, ta, idx)
    eps = 1e-7   # при eps ~1e-5 часть волокон переходит через I4 = 1 (излом закона), и расхождение ~1e-3
    fp, _ = _forces(geo, u + eps * v, mat, ta, idx, False)
    fm, _ = _forces(geo, u - eps * v, mat, ta, idx, False)
    fd = ((fp - fm) / (2 * eps)).ravel()
    an = K @ v.ravel()
    err = np.linalg.norm(fd - an) / np.linalg.norm(an)
    print(f"Ta = {ta:4.1f} кПа: относительное расхождение {err:.1e}", "пройдено" if err < 1e-6 else "НЕ ПРОЙДЕНО")

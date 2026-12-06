"""Баннер README: сердце 10 по КЭА и его цифровой двойник — предсказание графовой сети.

Слева — поверхность сетки, деформированная расчётом КЭА; справа — тот же расчёт,
предсказанный эмулятором (results/test_predictions.npz), в виде графа: узлы и рёбра.
Цвет — величина смещения |u|, мм, общая шкала.

Запуск из корня репозитория: python src/fig_banner.py . figures/banner.png
Нужен шрифт Inter (иначе matplotlib подставит шрифт по умолчанию).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from scipy.spatial import Delaunay

repo, out = sys.argv[1], sys.argv[2]
CASE, AZ, ELEV = 6, -60, 14          # расчёт с наибольшим p_ЛЖ на тестовом сердце 10

f = np.load(f"{repo}/data/fea/fea_10.npz")
pr = np.load(f"{repo}/results/test_predictions.npz", allow_pickle=True)
j = [i for i, c in enumerate(pr["cases"]) if c == "10"][CASE]
assert np.allclose(pr["params"][j], f["params"][CASE])
X = f["coords"].astype(float)
faces = f["faces"]
U_fea = f["u"][CASE].astype(float)
U_gnn = pr["u_pred"][j].astype(float)

# анатомические оси: z — верхушка -> основание, x — ПЖ -> ЛЖ
Xc = X - X.mean(0)
z = f["uvc_z"].astype(float)
ez = np.linalg.lstsq(np.c_[Xc, np.ones(len(Xc))], z - z.mean(), rcond=None)[0][:3]
ez /= np.linalg.norm(ez)
lv = np.load(f"{repo}/data/geom/geom_10.npz")["is_lv_node"].astype(bool)
v = Xc[lv].mean(0) - Xc[~lv].mean(0)
ex = v - (v @ ez) * ez; ex /= np.linalg.norm(ex)
R = np.stack([ex, np.cross(ez, ex), ez])

BG = "#0b1220"
cmap = LinearSegmentedColormap.from_list("heart", ["#1f3a68", "#2f6fb0", "#3fb6c9", "#f2c14e", "#e4572e"])
m_fea, m_gnn = np.linalg.norm(U_fea, axis=1), np.linalg.norm(U_gnn, axis=1)
norm = Normalize(np.percentile(m_fea, 2), np.percentile(m_fea, 98))
light = np.array([0.4, -0.6, 0.7]); light /= np.linalg.norm(light)

W, H = 16, 4.8
fig = plt.figure(figsize=(W, H), dpi=120, facecolor=BG)

# фон: сетка графа под текстом
rng = np.random.default_rng(3)
bg = fig.add_axes([0, 0, 1, 1], facecolor="none"); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")
pts = rng.random((150, 2)) * [W * 0.56, H]


def fade(pt):
    """Прозрачность фона: сетка заметна по краям и пропадает под текстом."""
    dx = max(0.0, abs(pt[0] - 4.3) - 3.6) / 1.2
    dy = max(0.0, abs(pt[1] - 2.35) - 1.35) / 0.6
    return min(1.0, np.hypot(dx, dy))


for s in Delaunay(pts).simplices:
    for a, b in ((0, 1), (1, 2), (2, 0)):
        p, q = pts[s[a]], pts[s[b]]
        w = fade((p + q) / 2)
        if np.linalg.norm(p - q) < 1.5 and w > 0.02:
            bg.plot([p[0], q[0]], [p[1], q[1]], color="#3fb6c9", alpha=0.16 * w, lw=0.9)
aw = np.array([fade(pt) for pt in pts])
bg.scatter(pts[:, 0], pts[:, 1], s=14, lw=0,
           c=[(0.247, 0.714, 0.788, 0.35 * a) for a in aw])


def heart_axes(rect):
    ax = fig.add_axes(rect, projection="3d", facecolor="none")
    ax.set_axis_off(); ax.view_init(elev=ELEV, azim=AZ); ax.set_box_aspect((1, 1, 1))
    return ax


def set_lim(ax, Y):
    lim = np.abs(Y).max() * 0.9
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)


# левое сердце — КЭА, поверхность
Y1 = (Xc + U_fea) @ R.T
ax1 = heart_axes([0.47, -0.02, 0.27, 1.0])
tri = Y1[faces]
n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
col = cmap(norm(m_fea[faces].mean(1))); col[:, :3] *= (0.55 + 0.45 * np.abs(n @ light))[:, None]
ax1.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolors="none", linewidths=0))
set_lim(ax1, Y1)

# правое сердце — предсказание эмулятора, граф: рёбра поверхности и узлы
Y2 = (Xc + U_gnn) @ R.T
ax2 = heart_axes([0.70, -0.02, 0.27, 1.0])
tri2 = Y2[faces]
ax2.add_collection3d(Poly3DCollection(tri2, facecolors=(0.043, 0.07, 0.125, 0.78), edgecolors="none", linewidths=0))
edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
ec = cmap(norm(m_gnn[edges].mean(1))); ec[:, 3] = 0.85
ax2.add_collection3d(Line3DCollection(Y2[edges], colors=ec, linewidths=0.55))
sn = np.unique(faces.ravel())
ax2.scatter(*Y2[sn].T, s=1.4, c=cmap(norm(m_gnn[sn])), depthshade=False, linewidths=0, alpha=0.9)
set_lim(ax2, Y1)

# текст
fb = fm.FontProperties(family="Inter Display", weight="bold")
fr = fm.FontProperties(family="Inter", weight="regular")
fmd = fm.FontProperties(family="Inter", weight="medium")
t = fig.add_axes([0, 0, 1, 1], facecolor="none"); t.axis("off")
t.text(0.045, 0.70, "Digital Heart Twin", color="white", fontproperties=fb, fontsize=46, transform=t.transAxes, va="center")
t.text(0.047, 0.535, "Графовая нейронная сеть как цифровой двойник сердца", color="#c9d6ea",
       fontproperties=fr, fontsize=18, transform=t.transAxes, va="center")
t.text(0.047, 0.46, "эмулятор конечно-элементного расчёта пассивной механики миокарда",
       color="#8fa3c0", fontproperties=fr, fontsize=13.5, transform=t.transAxes, va="center")
x = 0.047
for c in ["11 сердец по КТ", "R² = 0,932", "≈50× быстрее КЭА", "Django"]:
    tx = t.text(x, 0.28, c, color="#e8eef8", fontproperties=fmd, fontsize=13, transform=t.transAxes, va="center",
                bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.8", fc="#16223a", ec="#2f4a73", lw=1))
    fig.canvas.draw()
    x = tx.get_window_extent().transformed(t.transAxes.inverted()).x1 + 0.018

# подписи под сердцами и знак двойника
t.text(0.605, 0.07, "расчёт КЭА · 16 с", color="#c9d6ea", fontproperties=fmd, fontsize=12.5, transform=t.transAxes, ha="center")
t.text(0.835, 0.07, "графовая сеть · 0,3 с", color="#c9d6ea", fontproperties=fmd, fontsize=12.5, transform=t.transAxes, ha="center")
t.text(0.72, 0.50, "≈", color="#8fa3c0", fontproperties=fr, fontsize=34, transform=t.transAxes, ha="center", va="center")

# шкала
cax = fig.add_axes([0.972, 0.20, 0.006, 0.30])
cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
cb.outline.set_visible(False); cb.ax.tick_params(colors="#8fa3c0", length=0)
for l in cb.ax.get_yticklabels():
    l.set_fontproperties(fr); l.set_fontsize(9)
cax.set_title("|u|, мм", color="#8fa3c0", fontproperties=fr, fontsize=9.5, pad=6)

fig.savefig(out, facecolor=BG, dpi=120)

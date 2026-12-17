"""Рисунок 4.3 – Диастола по диаграмме Уиггерса и отклик статического эмулятора (сердце 10).

Данные: результат wiggers_experiment.py (JSON).
Запуск: python fig_4_3_wiggers.py wiggers.json ../figures/fig_4_3_wiggers.png
ЭКГ на панели а — схематическая (сумма гауссовых волн), только для разметки фаз во времени.
"""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as tk  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10})
d = json.load(open(sys.argv[1], encoding="utf-8"))
out = sys.argv[2]
S = d["series"]
t = np.array([r["t"] for r in S])
plv = np.array([r["p_lv"] for r in S])
prv = np.array([r["p_rv"] for r in S])
vlv = np.array([r["V_lv"] for r in S])
comma = tk.FuncFormatter(lambda v, p: ("%g" % round(v, 3)).replace(".", ","))

fig, ax = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.2, 1.6]})
# фазы
shade = {"изоволюмическое расслабление": "0.80", "быстрое наполнение": "0.92",
         "диастазис": "white", "систола предсердий": "0.86"}
short = {"изоволюмическое расслабление": "изовол.\nрасслабл.", "быстрое наполнение": "быстрое\nнаполнение",
         "диастазис": "диастазис", "систола предсердий": "систола\nпредсердий"}
for a in ax:
    for k, (t0, t1) in d["phases"].items():
        a.axvspan(t0, t1, color=shade[k], lw=0, zorder=0)
for k, (t0, t1) in d["phases"].items():
    ax[0].text((t0 + t1) / 2, 1.55, short[k], ha="center", va="bottom", fontsize=8)

# а) схематическая ЭКГ
tt = np.linspace(0, 0.8, 1601)
g = lambda c, w, h: h * np.exp(-0.5 * ((tt - c) / w) ** 2)
ecg = (g(0.0, 0.008, -0.15) + g(0.02, 0.010, 1.2) + g(0.04, 0.010, -0.3) + g(0.27, 0.035, 0.35)
       + g(0.645, 0.022, 0.18) + g(0.78, 0.008, -0.15) + g(0.80, 0.010, 1.2))
ax[0].plot(tt, ecg, color="0.1", lw=1.1)
for x, y, s in [(0.02, 1.28, "QRS"), (0.27, 0.45, "T"), (0.645, 0.28, "P"), (0.80, 1.28, "QRS")]:
    ax[0].text(x, y, s, ha="center", fontsize=9)
ax[0].set_ylim(-0.5, 2.2)
ax[0].set_yticks([])
ax[0].set_title("а) ЭКГ (схематически)", loc="left", fontsize=10)

# б) давления
ax[1].plot(t, plv, color="0.05", lw=1.6, label="левый желудочек")
ax[1].plot(t, prv, color="0.45", lw=1.4, ls="--", label="правый желудочек")
ax[1].set_ylabel("Давление,\nмм рт. ст.")
ax[1].set_ylim(0, 11)
ax[1].legend(fontsize=8, frameon=False, loc="upper left")
ax[1].set_title("б) давления, заданные по фазам диастолы", loc="left", fontsize=10)

# в) объём ЛЖ
ax[2].plot(t, vlv, color="0.05", lw=1.6, label="эмулятор")
ch = d["fea_checks"]
tp = {4.0: 0.44, 6.0: 0.68, 9.0: 0.80}
ax[2].scatter([tp[c["p_lv"]] for c in ch], [c["V_lv_fea"] for c in ch], s=36, facecolors="white",
              edgecolors="0.05", zorder=5, clip_on=False, label="контрольный КЭА")
ax[2].set_ylabel("Объём ЛЖ, мл")
ax[2].legend(fontsize=8, frameon=False, loc="upper left")
ax[2].set_title("в) объём левого желудочка по эмулятору", loc="left", fontsize=10)
ax[2].annotate("давление постоянно —\nобъём в модели не растёт", xy=(0.44, vlv[6]), xytext=(0.395, vlv[6] + 9),
               fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
for a, y in ((ax[1], 5.5), (ax[2], (vlv.min() + vlv.max()) / 2)):
    a.text(0.15, y, "систола:\nвне пассивной модели", ha="center", va="center", fontsize=8, color="0.35")
ax[2].set_xlabel("Время от начала комплекса QRS, с")
ax[2].set_xlim(0, 0.8)
for a in ax:
    a.xaxis.set_major_formatter(comma)
    a.yaxis.set_major_formatter(comma)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(out, dpi=200)
print(out)

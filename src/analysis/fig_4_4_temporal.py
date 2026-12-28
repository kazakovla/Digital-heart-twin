"""Рисунок 4.4 (прогноз всех моделей начинается с 0,40 с; ошибка в панели «в»
отнесена к средней по диастоле норме смещений). – Пространственно-временной эмулятор на тестовых сердцах.

а) объём ЛЖ по КЭА и по прогнозу по цепочке (две тестовые последовательности);
б) ошибка поля смещений при прогнозе по цепочке в зависимости от времени
   (среднее по тестовым последовательностям) для моделей k = 1, k = 3 и k = 3
   с истинными параметрами.
Данные: results/temporal/metrics_*.json (train_temporal.py).
Запуск: python fig_4_4_temporal.py <results/temporal> <out.png>
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as tk  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10})
R = Path(sys.argv[1])
out = sys.argv[2]
EV = json.loads((R / "eval_aligned.json").read_text(encoding="utf-8"))   # analysis/temporal_eval.py
M = {t: EV[t] for t in ("k1", "k3", "k3_oracle")}
comma = tk.FuncFormatter(lambda v, p: ("%g" % round(v, 3)).replace(".", ","))
pick = [("10", 0), ("11", 2)]

fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.15]})
for a, (case, i) in zip(ax[:2], pick):
    c3 = [c for c in M["k3"]["curves"] if c["case"] == case and c["i"] == i][0]
    c1 = [c for c in M["k1"]["curves"] if c["case"] == case and c["i"] == i][0]
    a.axvspan(0.38, 0.50, color="0.92", lw=0)
    a.plot(c3["t"], c3["V_fea"], "k-", lw=1.8, label="КЭА")
    a.plot(c3["t"], c3["V_pred"], "-", color="tab:red", lw=1.3, label="модель, k = 3")
    a.plot(c1["t"], c1["V_pred"], "--", color="tab:blue", lw=1.1, label="модель, k = 1")
    a.set_title(f"{'аб'[pick.index((case, i))]}) сердце {case}, расчёт {i + 1}", loc="left", fontsize=10)
    a.set_xlabel("Время от начала QRS, с")
    a.text(0.44, a.get_ylim()[1] - 0.04 * np.ptp(a.get_ylim()), "быстрое\nнаполнение", ha="center", va="top", fontsize=8, color="0.35")
ax[0].set_ylabel("Объём ЛЖ, мл")
ax[0].legend(fontsize=8, frameon=False, loc="lower right")

styles = {"k1": ("--", "tab:blue", "k = 1 (без истории)"), "k3": ("-", "tab:red", "k = 3"),
          "k3_oracle": (":", "k", "k = 3, параметры известны")}
for tag, (ls, col, lab) in styles.items():
    C = M[tag]["curves"]
    t = np.array(C[0]["t"])
    E = np.array([c["norm"] for c in C]) * 100
    ax[2].plot(t, E.mean(0), ls, color=col, lw=1.4, label=lab)
ax[2].axvspan(0.38, 0.50, color="0.92", lw=0)
ax[2].set_title("в) ошибка поля при прогнозе по цепочке", loc="left", fontsize=10)
ax[2].axvline(0.40, color="0.5", lw=0.8, ls=":")
ax[2].set_xlabel("Время от начала QRS, с")
ax[2].set_ylabel("‖û − u‖ / среднее ‖u‖, %")
ax[2].legend(fontsize=8, frameon=False, loc="upper left")
for a in ax:
    a.xaxis.set_major_formatter(comma)
    a.yaxis.set_major_formatter(comma)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(out, dpi=200)
print(out)

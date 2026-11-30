# Абляционный анализ и повторные запуски эмулятора (раздел 4.4 ВКР)

Дополнение к архиву `Digital-heart-twin_v3.zip`. Все модели обучены кодом
`src/train_hss.py` (версия 3) на исправленном наборе данных `data/geom`,
`data/fea`: 80 эпох, d = 96, 3 слоя, K = 16, обучение — сердца 01–07,
валидация — 08–09, тест — 10–11 (полные сетки).

Полные архивы доступны в [релизе v3](https://github.com/kazakovla/Digital-heart-twin/releases/tag/v3):
[основной архив](https://github.com/kazakovla/Digital-heart-twin/releases/download/v3/Digital-heart-twin_v3.zip)
и [архив абляций с весами и предсказаниями](https://github.com/kazakovla/Digital-heart-twin/releases/download/v3/Digital-heart-twin_v3_ablations.zip).

## Состав

| Каталог | Вариант | Команда |
|---|---|---|
| `run_base` | базовая модель (основная, она же в `results/` репозитория) | `--ablation none --seed 0` |
| `run_base_s1`, `run_base_s2` | повторные запуски базовой модели | `--ablation none --seed 1` / `--seed 2` |
| `run_knn` | ближайшие соседи вместо стратифицированных окрестностей | `--ablation knn` |
| `run_uniform` | равномерное усреднение вместо внимания | `--ablation uniform` |
| `run_onehot` | бинарные метки границ вместо полей Лапласа | `--ablation onehot` |
| `run_nocoords` | без абсолютных координат узлов | `--ablation nocoords` |
| `run_nocoords_onehot` | без координат и без полей Лапласа | `--ablation nocoords_onehot` |
| `archive_v2_before_septum_fix/` | первые абляции на наборе с ошибкой разметки перегородки (для сравнения устойчивости выводов, раздел 4.4) | — |

В каждом каталоге: `hss_model.pt` — веса; `hss_metrics.json` — метрики,
конфигурация, история обучения, профиль внимания; `test_report.json` —
ошибки по 32 тестовым расчётам; `test_predictions.npz` — предсказания на
полных сетках тестовых сердец; `train_log.txt` — журнал обучения;
`regions.json` (где есть) — ошибки по областям сердца
(`src/analysis/error_by_region.py`).

Пути к данным в `hss_metrics.json` указывают на рабочую машину, где
выполнялось обучение; для повторного запуска используйте пути своей копии
репозитория (`--geom-dir`, `--fea-dir`).

## Сводка

[`summary.txt`](summary.txt) получен командой
`python ablation_summary.py . base base_s1 base_s2 knn uniform onehot nocoords nocoords_onehot`.
Обозначения: val, train, sub, full — относительная ошибка поля
‖û − u‖/‖u‖, % (валидация, обучение, тест на прореженном графе, тест на
полной сетке); node, med, p95 — средняя, медианная ошибка в узле и 95-й
перцентиль, мм; Errm — метрика Err_mean, %; t — время эмулятора (нестабильно
на облачной машине, для оценки быстродействия см.
`results/benchmark_interleaved_10.json` в репозитории); attn — средние веса
внимания по стратам SC1–SC5.

Критерий Уилкоксона на 32 расчётах двух сердец преувеличивает значимость:
повторные запуски одной модели (`base_s1`, `base_s2`) формально «значимо»
отличаются от `base`. Поэтому эффект варианта сравнивается с разбросом трёх
запусков базовой модели (24,0 ± 0,6 %).

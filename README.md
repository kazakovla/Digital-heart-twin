![Digital Heart Twin](figures/banner.png)

# Digital heart twin: GNN-эмулятор биомеханики сердца

Программная часть ВКР магистра «Графовая модель машинного обучения
в применении к цифровому двойнику сердца» (Л. А. Казаков, РУДН, 2027).

Цифровой двойник сердца строится на графовой нейронной сети по схеме
HeartSimSage (Shi, Chen, Vedula, 2026): эмулятор заменяет
конечно-элементный анализ (КЭА) пассивной механики бивентрикулярного
миокарда и предсказывает поле смещений по сетке конкретного пациента,
давлениям в камерах и параметрам ткани. В репозитории — полный цикл:
подготовка 11 реальных сеток сердца по КТ, собственный КЭ-решатель,
набор из 176 решений, обучение и проверка эмулятора с разбиением по
пациентам, абляционный анализ и веб-приложение на Django.

**Основные результаты** (два сердца, не участвовавшие в обучении):
коэффициент детерминации поля смещений R² = 0,932, относительная ошибка
поля 24,6 %, медианная ошибка в узле 0,34 мм; эмулятор быстрее КЭА
примерно в 50 раз. Подробности — `results/ОТЧЁТ.md`.

## Структура

| Путь | Назначение |
|---|---|
| `heartsim_sage.py` | Компактная учебная реализация архитектуры: граф из сетки, поля Лапласа–Дирихле, стратифицированные окрестности, 5 модулей сети, обучение на подмножествах, персонализация β. Демонстрация — на реальной сетке. |
| `generate_illustrations.py` | Иллюстрации к описанию метода (реальная сетка). |
| `src/prepare_meshes.py` | Подготовка сеток из открытого набора Rodero et al. (2021), Zenodo 4590294. |
| `src/fix_face_orientation.py` | Исправление ориентации граней в готовых `data/geom/*.npz`. |
| `src/fix_septum_labels.py` | Исправление и контроль разметки границ: правожелудочковая поверхность перегородки — эндокард ПЖ (лучевой тест), согласование типов по связности (версия 3). |
| `src/fem_core.py`, `src/fem_solver.py` | Нелинейный КЭ-решатель пассивного наполнения (давление на эндокарде, условия Робена на эпикарде и базе). |
| `src/verify_solver.py` | Проверки решателя (конечные разности, patch-тест). |
| `src/generate_dataset.py` | Набор решений КЭА с контролем разметки границ и объёмов полостей. |
| `src/graph_features.py`, `src/hss_model.py`, `src/train_hss.py` | Признаки графа, модель и обучение эмулятора (разбиение по пациентам); ключ `--ablation` — варианты для абляционного анализа. |
| `src/analysis/` | Анализ ошибок по областям сердца, сводка абляций, замер быстродействия. |
| `src/fig_mesh.py`, `src/fig_results.py`, `src/make_report.py`, `src/fig_banner.py` | Рисунок расчётной сетки, рисунки и сводка результатов эксперимента, баннер README. |
| `data/geom`, `data/fea` | 11 сеток и 176 решений КЭА. |
| `results/` | Метрики, предсказания на тесте, веса модели, `ОТЧЁТ.md`. |
| `web/` | Веб-приложение на Django (глава 5 ВКР): расчёт, контрольный КЭА, 3D-визуализация, серия нагружения — см. `web/README.md`. |

## Воспроизведение

```bash
pip install numpy scipy torch matplotlib pypardiso   # без pypardiso КЭА в ~3 раза медленнее
python src/verify_solver.py
python src/fix_face_orientation.py                    # только для старых geom-файлов
python src/fix_septum_labels.py                       # только для geom-файлов до версии 3
python src/generate_dataset.py --n-per-geom 16        # из корня репозитория, ~45 мин на 2 ядрах
cd src
python train_hss.py --epochs 80                       # ~1 ч на 2 ядрах; --ablation knn|uniform|onehot|nocoords|nocoords_onehot
python analysis/error_by_region.py ../results         # ошибки по областям сердца
python analysis/benchmark_speed.py                    # быстродействие (на свободном процессоре)
python fig_mesh.py && python fig_results.py && python make_report.py
cd .. && python generate_illustrations.py && python heartsim_sage.py
```

Подготовка сеток с нуля (`src/prepare_meshes.py`) дополнительно требует
`pyvista`, `pyacvd`, `tetgen` и загрузки исходных данных с Zenodo.

## Источники данных

- Rodero C. et al. Virtual cohort of adult healthy four-chamber heart meshes
  from CT images. Zenodo, 2021, record 4590294 (CC BY 4.0).
## Основные источники

- Shi L., Chen Y., Vedula V. HeartSimSage: attention-enhanced graph neural
  networks for accelerating cardiac mechanics modeling // Journal of
  Computational Physics. 2026. Vol. 560. Art. 114895.
  DOI: 10.1016/j.jcp.2026.114895. Открытая версия:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13160281/ ; препринт:
  arXiv:2504.18968.
- Cini A., Marisca I., Zambon D., Alippi C. Graph deep learning for time
  series forecasting // ACM Computing Surveys. 2025. Vol. 57, № 12.
  DOI: 10.1145/3742784.

## Дальнейшая работа

Следующий этап — прогноз временных рядов на графе по схеме Cini et al.,
где цифровым двойником служит построенный эмулятор. Вершины графа — узлы
сетки сердца, ряд в вершине — смещение узла, внешнее воздействие —
давления в камерах. Модель по наблюдённой истории состояний прогнозирует
следующие, не зная параметров ткани пациента. Отдельно исследуется выбор
шага по времени Δt и длины наблюдаемой истории.

История изменений — см. `CHANGELOG.md`.

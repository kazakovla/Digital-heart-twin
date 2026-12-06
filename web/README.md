# Веб-приложение цифрового двойника сердца (Django)

Глава 5 ВКР. Делает графовый эмулятор (главы 3–4) доступным через браузер:
загрузка сетки пациента с контролем разметки границ, расчёт поля смещений и
объёмов полостей эмулятором, контрольный КЭА с метриками главы 4, серия
нагружения (кривая «давление — объём»), трёхмерная визуализация (three.js)
со срезом по длинной оси, хранение и выгрузка результатов.

Вычислительный слой (`twin/services.py`) вызывает код `src/` без изменений,
поэтому приложение воспроизводит результаты главы 4: на 32 тестовых расчётах
δ = 24,64 %.

## Запуск

```bash
pip install -r requirements.txt          # Django, NumPy, SciPy, PyTorch (+ pypardiso)
cd web
python manage.py migrate
python manage.py import_geometries --prepare   # 11 сеток из data/geom, ~25 с
python manage.py runserver                     # http://127.0.0.1:8000/
python manage.py test twin                     # 6 тестов, ~80 с
```

Администрирование: `python manage.py createsuperuser`, затем `/admin/`.
Для работы в сети: переменные `DJANGO_SECRET_KEY`, `DJANGO_DEBUG=0`,
`DJANGO_ALLOWED_HOSTS`. Другие веса эмулятора: переменная `TWIN_MODEL`.

## Структура

| Файл | Назначение |
|---|---|
| `twin/models.py` | Geometry, Simulation, Sweep; диапазоны параметров |
| `twin/services.py` | контроль сетки, граф (кэш), эмулятор, КЭА, метрики, данные для 3D |
| `twin/views.py`, `urls.py`, `forms.py` | страницы и запросы |
| `twin/templates/`, `twin/static/` | шаблоны, стили, `viewer.js` (three.js 0.170, в комплекте) |
| `twin/management/commands/import_geometries.py` | импорт сеток репозитория |
| `twin/tests.py` | тесты на реальной тестовой сетке 10 |

Не является медицинским изделием; результаты характеризуют упрощённую
модель пассивной механики миокарда (раздел 3.3 ВКР).

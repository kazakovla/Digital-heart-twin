"""
Импорт сеток репозитория (data/geom/geom_XX.npz) в базу приложения.

    python manage.py import_geometries            # все 11 сеток
    python manage.py import_geometries --cases 10 11 --prepare
"""
from pathlib import Path

from django.conf import settings
from django.core.files import File
from django.core.management.base import BaseCommand

from twin import services as S
from twin.models import Geometry

ROLE = {**{f"{i:02d}": "обучение" for i in range(1, 8)}, "08": "валидация", "09": "валидация",
        "10": "тест", "11": "тест"}


class Command(BaseCommand):
    help = "Импорт расчётных сеток из data/geom репозитория"

    def add_arguments(self, parser):
        parser.add_argument("--src", default=str(settings.REPO_DIR / "data" / "geom"))
        parser.add_argument("--cases", nargs="*", help="номера случаев, например 10 11")
        parser.add_argument("--prepare", action="store_true",
                            help="сразу построить графы эмулятора (около 3 с на сетку)")

    def handle(self, *args, **opt):
        files = sorted(Path(opt["src"]).glob("geom_*.npz"))
        if opt["cases"]:
            files = [f for f in files if f.stem.split("_")[1] in opt["cases"]]
        for f in files:
            case = f.stem.split("_")[1]
            name = f"Пациент {case}" + (f" ({ROLE[case]})" if case in ROLE else "")
            if Geometry.objects.filter(name=name).exists():
                self.stdout.write(f"{name}: уже есть, пропуск")
                continue
            g = Geometry(name=name, source=f"Rodero et al., 2021, Zenodo 4590294; файл {f.name}")
            with open(f, "rb") as fh:
                g.file.save(f"geom_{case}.npz", File(fh), save=False)
            info = S.inspect_geometry(g.file.path)
            info.pop("fixed")
            for k, v in info.items():
                setattr(g, k, v)
            g.save()
            msg = (f"{name}: {g.n_nodes} узлов, V ЛЖ {g.v_lv0_ml:.1f} мл, V ПЖ {g.v_rv0_ml:.1f} мл, "
                   f"разметка {'в норме' if g.labels_ok else 'ОШИБКА'}")
            if opt["prepare"]:
                _, t = S.prepare_graph(g)
                g.graph_prep_s = t
                g.save(update_fields=["graph_prep_s"])
                msg += f", граф {t:.1f} с"
            self.stdout.write(self.style.SUCCESS(msg))

"""
Тесты веб-приложения.

    python manage.py test twin

Используется настоящая тестовая сетка пациента 10 (data/geom) и обученный
эмулятор: проверяется, что приложение воспроизводит результат главы 4
(ошибка относительно КЭА того же порядка, что на тесте), а не только то,
что страницы открываются.
"""
import io
import shutil
import tempfile
from pathlib import Path

import numpy as np
from django.conf import settings
from django.core.files import File
from django.test import TestCase, override_settings
from django.urls import reverse

from . import services as S
from .models import PARAM_KEYS, Geometry, Simulation

GEOM = settings.REPO_DIR / "data" / "geom" / "geom_10.npz"
FEA = settings.REPO_DIR / "data" / "fea" / "fea_10.npz"
MEDIA = tempfile.mkdtemp(prefix="twin_test_media_")


@override_settings(MEDIA_ROOT=MEDIA)
class TwinTests(TestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(MEDIA, ignore_errors=True)

    def _geometry(self):
        g = Geometry(name="Пациент 10", source="test")
        with open(GEOM, "rb") as fh:
            g.file.save("geom_10.npz", File(fh), save=False)
        info = S.inspect_geometry(g.file.path)
        info.pop("fixed")
        for k, v in info.items():
            setattr(g, k, v)
        g.save()
        return g

    def test_inspect_geometry(self):
        info = S.inspect_geometry(GEOM)
        self.assertTrue(info["labels_ok"])
        self.assertGreater(info["v_lv0_ml"], 20)
        self.assertGreater(info["v_rv0_ml"], 20)

    def test_upload_rejects_bad_file(self):
        bad = io.BytesIO()
        np.savez(bad, coords=np.zeros((4, 3)))
        bad.seek(0)
        bad.name = "bad.npz"
        r = self.client.post(reverse("twin:geometry_upload"),
                             {"name": "x", "source": "", "file": bad})
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "нет обязательных полей")
        self.assertEqual(Geometry.objects.count(), 0)

    def test_emulator_matches_dataset(self):
        """Эмулятор в приложении == эмулятор главы 4 (та же ошибка к КЭА)."""
        g = self._geometry()
        fea = np.load(FEA)
        errs = []
        for i in range(4):
            u, _ = S.run_emulator(g, fea["params"][i])
            errs.append(S.compare_fields(u, fea["u"][i].astype(np.float64))["err_rel_l2"])
        self.assertLess(np.mean(errs), 0.40)       # на тесте гл. 4: 0,24-0,28

    def test_simulation_flow(self):
        g = self._geometry()
        params = dict(zip(PARAM_KEYS, [2.0, 10.0, 4.0, 10.0, 0.4, 0.2, 2.0]))
        r = self.client.post(reverse("twin:simulate", args=[g.pk]), params)
        sim = Simulation.objects.get()
        self.assertRedirects(r, sim.get_absolute_url())
        self.assertGreater(sim.u_max_mm, 1.0)
        self.assertGreater(sim.dv_lv, 0.0)
        self.assertContains(self.client.get(sim.get_absolute_url()), "Расчёт №")
        data = self.client.get(reverse("twin:simulation_field", args=[sim.pk])).json()
        self.assertEqual(len(data["fields"]["emu"]), len(data["coords"]))
        self.assertEqual(self.client.get(
            reverse("twin:simulation_download", args=[sim.pk, "csv"])).status_code, 200)

    def test_out_of_range_rejected(self):
        g = self._geometry()
        params = dict(zip(PARAM_KEYS, [2.0, 10.0, 4.0, 99.0, 0.4, 0.2, 2.0]))
        r = self.client.post(reverse("twin:simulate", args=[g.pk]), params)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(Simulation.objects.count(), 0)

    def test_sweep(self):
        g = self._geometry()
        r = self.client.post(reverse("twin:sweep_create", args=[g.pk]),
                             {"mu": 2, "kf": 10, "ks": 4, "p_ratio": 0.4, "k_epi": 0.2,
                              "k_base": 2, "p_from": 4, "p_to": 16, "n_points": 4})
        sw = g.sweeps.get()
        self.assertRedirects(r, sw.get_absolute_url())
        self.assertEqual(len(sw.v_lv_ml), 5)                  # + ненагруженное состояние
        self.assertTrue(all(b > a for a, b in zip(sw.v_lv_ml, sw.v_lv_ml[1:])))   # V ЛЖ растёт

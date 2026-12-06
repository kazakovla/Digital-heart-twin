"""
Модель данных цифрового двойника.

Geometry   -- расчётная сетка пациента (файл .npz в формате data/geom) и
              сведения о ней; граф и признаки эмулятора кэшируются на диске.
Simulation -- один расчёт: параметры материала и нагрузки, поле смещений,
              рассчитанное эмулятором, и (по запросу) контрольный расчёт КЭА.
Sweep      -- серия расчётов при пошаговом росте давления в ЛЖ (траектория
              квазистатического наполнения) с кривой «давление -- объём».
"""
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.urls import reverse

# Диапазоны параметров -- те же, что в плане вычислительного эксперимента
# (src/generate_dataset.py, RANGES); вне них эмулятор экстраполирует.
PARAM_RANGES = {
    "mu": (1.0, 4.0, "μ, кПа", "модуль сдвига неогуковской матрицы"),
    "kf": (4.0, 20.0, "k_f, кПа", "жёсткость армирования вдоль волокон"),
    "ks": (1.5, 8.0, "k_s, кПа", "жёсткость армирования вдоль слоёв"),
    "p_lv": (4.0, 18.0, "p_ЛЖ, мм рт. ст.", "давление в полости ЛЖ"),
    "p_ratio": (0.25, 0.55, "p_ПЖ / p_ЛЖ", "отношение давлений ПЖ и ЛЖ"),
    "k_epi": (0.05, 0.40, "k_эпи, кПа/мм", "жёсткость опоры на эпикарде"),
    "k_base": (0.8, 4.0, "k_осн, кПа/мм", "жёсткость опоры на основании"),
}
PARAM_KEYS = list(PARAM_RANGES)
PARAM_DEFAULTS = {"mu": 2.0, "kf": 10.0, "ks": 4.0, "p_lv": 10.0,
                  "p_ratio": 0.4, "k_epi": 0.2, "k_base": 2.0}


def _range(key):
    lo, hi = PARAM_RANGES[key][:2]
    return [MinValueValidator(lo), MaxValueValidator(hi)]


class Geometry(models.Model):
    name = models.CharField("название", max_length=100)
    source = models.CharField("источник", max_length=200, blank=True)
    file = models.FileField("файл сетки (.npz)", upload_to="geom/")
    n_nodes = models.PositiveIntegerField("узлов", default=0)
    n_elements = models.PositiveIntegerField("тетраэдров", default=0)
    n_faces = models.PositiveIntegerField("граней поверхности", default=0)
    v_lv0_ml = models.FloatField("объём полости ЛЖ, мл", default=0.0)
    v_rv0_ml = models.FloatField("объём полости ПЖ, мл", default=0.0)
    labels_ok = models.BooleanField("разметка границ прошла контроль", default=False)
    epi_facing_frac = models.FloatField("доля эпикарда, обращённого в полость", default=0.0)
    graph_prep_s = models.FloatField("время подготовки графа, с", null=True, blank=True)
    created = models.DateTimeField("загружена", auto_now_add=True)

    class Meta:
        verbose_name = "геометрия"
        verbose_name_plural = "геометрии"
        ordering = ["name"]

    def __str__(self):
        return self.name

    def get_absolute_url(self):
        return reverse("twin:geometry", args=[self.pk])


class Simulation(models.Model):
    geometry = models.ForeignKey(Geometry, on_delete=models.CASCADE,
                                 related_name="simulations", verbose_name="геометрия")
    mu = models.FloatField(PARAM_RANGES["mu"][2], validators=_range("mu"))
    kf = models.FloatField(PARAM_RANGES["kf"][2], validators=_range("kf"))
    ks = models.FloatField(PARAM_RANGES["ks"][2], validators=_range("ks"))
    p_lv = models.FloatField(PARAM_RANGES["p_lv"][2], validators=_range("p_lv"))
    p_ratio = models.FloatField(PARAM_RANGES["p_ratio"][2], validators=_range("p_ratio"))
    k_epi = models.FloatField(PARAM_RANGES["k_epi"][2], validators=_range("k_epi"))
    k_base = models.FloatField(PARAM_RANGES["k_base"][2], validators=_range("k_base"))
    note = models.CharField("комментарий", max_length=200, blank=True)
    created = models.DateTimeField("создан", auto_now_add=True)

    # результат эмулятора
    emu_file = models.FileField("поле смещений (эмулятор)", upload_to="results/", blank=True)
    emu_time_s = models.FloatField("время эмулятора, с", null=True, blank=True)
    u_max_mm = models.FloatField("max |u|, мм", null=True, blank=True)
    u_mean_mm = models.FloatField("среднее |u|, мм", null=True, blank=True)
    dv_lv = models.FloatField("ΔV ЛЖ, %", null=True, blank=True)
    dv_rv = models.FloatField("ΔV ПЖ, %", null=True, blank=True)

    # контрольный расчёт КЭА (необязательный)
    fea_file = models.FileField("поле смещений (КЭА)", upload_to="results/", blank=True)
    fea_time_s = models.FloatField("время КЭА, с", null=True, blank=True)
    fea_u_max_mm = models.FloatField("max |u| КЭА, мм", null=True, blank=True)
    fea_dv_lv = models.FloatField("ΔV ЛЖ (КЭА), %", null=True, blank=True)
    fea_dv_rv = models.FloatField("ΔV ПЖ (КЭА), %", null=True, blank=True)
    err_rel_l2 = models.FloatField("δ = ‖û−u‖/‖u‖", null=True, blank=True)
    err_node_mean_mm = models.FloatField("средняя ошибка в узле, мм", null=True, blank=True)
    err_node_p95_mm = models.FloatField("p95 ошибки в узле, мм", null=True, blank=True)

    class Meta:
        verbose_name = "расчёт"
        verbose_name_plural = "расчёты"
        ordering = ["-created"]

    def __str__(self):
        return f"Расчёт №{self.pk} ({self.geometry})"

    def get_absolute_url(self):
        return reverse("twin:simulation", args=[self.pk])

    @property
    def params(self):
        return [getattr(self, k) for k in PARAM_KEYS]

    @property
    def p_rv(self):
        return self.p_lv * self.p_ratio

    @property
    def speedup(self):
        if self.fea_time_s and self.emu_time_s:
            return self.fea_time_s / self.emu_time_s
        return None

    def in_training_range(self):
        return all(PARAM_RANGES[k][0] <= getattr(self, k) <= PARAM_RANGES[k][1]
                   for k in PARAM_KEYS)


class Sweep(models.Model):
    geometry = models.ForeignKey(Geometry, on_delete=models.CASCADE,
                                 related_name="sweeps", verbose_name="геометрия")
    mu = models.FloatField(PARAM_RANGES["mu"][2], validators=_range("mu"))
    kf = models.FloatField(PARAM_RANGES["kf"][2], validators=_range("kf"))
    ks = models.FloatField(PARAM_RANGES["ks"][2], validators=_range("ks"))
    p_ratio = models.FloatField(PARAM_RANGES["p_ratio"][2], validators=_range("p_ratio"))
    k_epi = models.FloatField(PARAM_RANGES["k_epi"][2], validators=_range("k_epi"))
    k_base = models.FloatField(PARAM_RANGES["k_base"][2], validators=_range("k_base"))
    p_from = models.FloatField("p_ЛЖ от, мм рт. ст.", default=4.0, validators=_range("p_lv"))
    p_to = models.FloatField("p_ЛЖ до, мм рт. ст.", default=18.0, validators=_range("p_lv"))
    n_points = models.PositiveSmallIntegerField(
        "число точек", default=8, validators=[MinValueValidator(2), MaxValueValidator(25)])
    # результаты: списки чисел в JSON
    pressures = models.JSONField("давления ЛЖ", default=list)
    v_lv_ml = models.JSONField("объёмы ЛЖ, мл", default=list)
    v_rv_ml = models.JSONField("объёмы ПЖ, мл", default=list)
    u_max_mm = models.JSONField("max |u|, мм", default=list)
    total_time_s = models.FloatField("время серии, с", null=True, blank=True)
    created = models.DateTimeField("создана", auto_now_add=True)

    class Meta:
        verbose_name = "серия нагружения"
        verbose_name_plural = "серии нагружения"
        ordering = ["-created"]

    def __str__(self):
        return f"Серия №{self.pk} ({self.geometry})"

    def get_absolute_url(self):
        return reverse("twin:sweep", args=[self.pk])

from django import forms

from .models import PARAM_DEFAULTS, PARAM_KEYS, PARAM_RANGES, Simulation, Sweep


class GeometryUploadForm(forms.Form):
    name = forms.CharField(label="Название", max_length=100)
    source = forms.CharField(label="Источник данных", max_length=200, required=False,
                             help_text="например: Rodero et al., 2021, Zenodo 4590294, случай 05")
    file = forms.FileField(label="Файл сетки (.npz)",
                           help_text="формат data/geom: coords, elements, f0, s0, faces, "
                                     "face_type, uvc_z, is_lv_node")
    auto_fix = forms.BooleanField(
        label="Исправить разметку границ автоматически, если контроль не пройден",
        required=False, initial=True)

    def clean_file(self):
        f = self.cleaned_data["file"]
        if not f.name.lower().endswith(".npz"):
            raise forms.ValidationError("Нужен файл .npz")
        return f


def _param_widgets(keys):
    w = {}
    for k in keys:
        lo, hi = PARAM_RANGES[k][:2]
        w[k] = forms.NumberInput(attrs={"step": "any", "min": lo, "max": hi})
    return w


class SimulationForm(forms.ModelForm):
    with_fea = forms.BooleanField(label="Сразу выполнить контрольный КЭА (около 15 с)",
                                  required=False)

    class Meta:
        model = Simulation
        fields = PARAM_KEYS + ["note"]
        widgets = _param_widgets(PARAM_KEYS)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if not self.is_bound:
            for k, v in PARAM_DEFAULTS.items():
                self.fields[k].initial = v
        for k in PARAM_KEYS:
            lo, hi, _, descr = PARAM_RANGES[k]
            self.fields[k].help_text = f"{descr}; {lo:g}…{hi:g}"


class SweepForm(forms.ModelForm):
    class Meta:
        model = Sweep
        fields = ["mu", "kf", "ks", "p_ratio", "k_epi", "k_base", "p_from", "p_to", "n_points"]
        widgets = _param_widgets(["mu", "kf", "ks", "p_ratio", "k_epi", "k_base"])

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if not self.is_bound:
            for k in ("mu", "kf", "ks", "p_ratio", "k_epi", "k_base"):
                self.fields[k].initial = PARAM_DEFAULTS[k]

    def clean(self):
        c = super().clean()
        if c.get("p_from") is not None and c.get("p_to") is not None and c["p_from"] >= c["p_to"]:
            raise forms.ValidationError("Начальное давление должно быть меньше конечного")
        return c

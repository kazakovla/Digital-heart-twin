import csv
import io
import json
import secrets
import time

import numpy as np
from django.conf import settings
from django.contrib import messages
from django.http import FileResponse, Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from . import services as S
from .forms import GeometryUploadForm, SimulationForm, SweepForm
from .models import PARAM_KEYS, PARAM_RANGES, Geometry, Simulation, Sweep


def _test_metrics():
    """Метрики эмулятора на тестовых пациентах из results/hss_metrics.json."""
    try:
        m = json.loads(settings.TWIN["METRICS_PATH"].read_text("utf-8"))
        t = m["metrics"]["test_full"]
        return {"delta": t.get("err_l2_rel"), "r2": t.get("r2"),
                "node_err": t.get("node_err_mm"), "split": m.get("split")}
    except Exception:   # файл метрик необязателен
        return None


def index(request):
    try:
        info = S.model_info()
    except FileNotFoundError as exc:
        info = {"error": str(exc)}
    return render(request, "twin/index.html", {
        "geometries": Geometry.objects.all(),
        "recent": Simulation.objects.select_related("geometry")[:10],
        "model": info, "metrics": _test_metrics(),
    })


def geometry_upload(request):
    form = GeometryUploadForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        g = Geometry(name=form.cleaned_data["name"], source=form.cleaned_data["source"])
        g.file.save(f"geom_{secrets.token_hex(4)}.npz", form.cleaned_data["file"], save=False)
        try:
            info = S.inspect_geometry(g.file.path, auto_fix=form.cleaned_data["auto_fix"])
        except S.GeometryError as exc:
            g.file.delete(save=False)
            form.add_error("file", str(exc))
        else:
            fixed = info.pop("fixed")
            for k, v in info.items():
                setattr(g, k, v)
            g.save()
            if fixed:
                messages.info(request, "Разметка границ исправлена автоматически "
                                       "(правожелудочковая поверхность перегородки).")
            if not g.labels_ok:
                messages.warning(request, f"Контроль разметки не пройден: "
                                          f"{g.epi_facing_frac:.1%} эпикарда обращено в полость. "
                                          f"Результаты расчётов на этой сетке недостоверны.")
            return redirect(g)
    return render(request, "twin/geometry_upload.html", {"form": form})


def geometry_detail(request, pk, sim_form=None, sweep_form=None):
    g = get_object_or_404(Geometry, pk=pk)
    return render(request, "twin/geometry.html", {
        "g": g, "sim_form": sim_form or SimulationForm(),
        "sweep_form": sweep_form or SweepForm(),
        "simulations": g.simulations.all(), "sweeps": g.sweeps.all(),
    })


def geometry_surface(request, pk):
    g = get_object_or_404(Geometry, pk=pk)
    return JsonResponse(S.surface_payload(S.load_npz(g.file.path), {}))


@require_POST
def geometry_delete(request, pk):
    g = get_object_or_404(Geometry, pk=pk)
    S.drop_graph_cache(g)
    for s in g.simulations.all():
        s.emu_file.delete(save=False)
        s.fea_file.delete(save=False)
    g.file.delete(save=False)
    g.delete()
    messages.info(request, "Геометрия и её расчёты удалены.")
    return redirect("twin:index")


def _run_emulator(sim: Simulation, geom: dict) -> None:
    g = sim.geometry
    _, t_prep = S.prepare_graph(g)
    if t_prep:
        g.graph_prep_s = t_prep
        g.save(update_fields=["graph_prep_s"])
    u, dt = S.run_emulator(g, sim.params)
    st = S.field_stats(geom, u, (g.v_lv0_ml, g.v_rv0_ml))
    sim.emu_time_s, sim.u_max_mm, sim.u_mean_mm = dt, st["u_max_mm"], st["u_mean_mm"]
    sim.dv_lv, sim.dv_rv = st["dv_lv"], st["dv_rv"]
    S.save_field(sim.emu_file, f"emu_{sim.pk}.npy", u)


def _run_fea(sim: Simulation, geom: dict) -> bool:
    g = sim.geometry
    u, dt, info = S.run_fea(g, sim.params)
    if not info.get("ok"):
        return False
    st = S.field_stats(geom, u, (g.v_lv0_ml, g.v_rv0_ml))
    sim.fea_time_s, sim.fea_u_max_mm = dt, st["u_max_mm"]
    sim.fea_dv_lv, sim.fea_dv_rv = st["dv_lv"], st["dv_rv"]
    S.save_field(sim.fea_file, f"fea_{sim.pk}.npy", u)
    u_emu = S.load_field(sim.emu_file)
    if u_emu is not None:
        for k, v in S.compare_fields(u_emu, u).items():
            setattr(sim, k, v)
    return True


@require_POST
def simulate(request, pk):
    g = get_object_or_404(Geometry, pk=pk)
    form = SimulationForm(request.POST)
    if not form.is_valid():
        return geometry_detail(request, pk, sim_form=form)
    sim = form.save(commit=False)
    sim.geometry = g
    sim.save()
    geom = S.load_npz(g.file.path)
    _run_emulator(sim, geom)
    if form.cleaned_data.get("with_fea") and not _run_fea(sim, geom):
        messages.warning(request, "КЭА не сошёлся при этих параметрах.")
    sim.save()
    return redirect(sim)


def simulation_detail(request, pk):
    sim = get_object_or_404(Simulation.objects.select_related("geometry"), pk=pk)
    rows = [(PARAM_RANGES[k][2], getattr(sim, k)) for k in PARAM_KEYS]
    return render(request, "twin/simulation.html", {"sim": sim, "g": sim.geometry, "rows": rows})


@require_POST
def simulation_fea(request, pk):
    sim = get_object_or_404(Simulation.objects.select_related("geometry"), pk=pk)
    if not _run_fea(sim, S.load_npz(sim.geometry.file.path)):
        messages.warning(request, "КЭА не сошёлся при этих параметрах.")
    sim.save()
    return redirect(sim)


def simulation_field(request, pk):
    sim = get_object_or_404(Simulation.objects.select_related("geometry"), pk=pk)
    geom = S.load_npz(sim.geometry.file.path)
    u_emu, u_fea = S.load_field(sim.emu_file), S.load_field(sim.fea_file)
    fields = {"emu": u_emu, "fea": u_fea}
    if u_emu is not None and u_fea is not None:
        fields["err"] = u_emu - u_fea
    return JsonResponse(S.surface_payload(geom, fields))


def simulation_download(request, pk, fmt):
    sim = get_object_or_404(Simulation.objects.select_related("geometry"), pk=pk)
    geom = S.load_npz(sim.geometry.file.path)
    u_emu, u_fea = S.load_field(sim.emu_file), S.load_field(sim.fea_file)
    if fmt == "npz":
        buf = io.BytesIO()
        extra = {"u_fea": u_fea.astype(np.float32)} if u_fea is not None else {}
        np.savez_compressed(buf, coords=geom["coords"], params=np.asarray(sim.params, np.float32),
                            param_keys=np.array(PARAM_KEYS), u_emu=u_emu.astype(np.float32), **extra)
        buf.seek(0)
        return FileResponse(buf, as_attachment=True, filename=f"simulation_{sim.pk}.npz")
    if fmt == "csv":
        out = io.StringIO()
        w = csv.writer(out)
        head = ["node", "x", "y", "z", "ux_emu", "uy_emu", "uz_emu"]
        if u_fea is not None:
            head += ["ux_fea", "uy_fea", "uz_fea"]
        w.writerow(head)
        for i, x in enumerate(geom["coords"]):
            row = [i, *np.round(x, 4), *np.round(u_emu[i], 5)]
            if u_fea is not None:
                row += list(np.round(u_fea[i], 5))
            w.writerow(row)
        resp = HttpResponse(out.getvalue(), content_type="text/csv; charset=utf-8")
        resp["Content-Disposition"] = f'attachment; filename="simulation_{sim.pk}.csv"'
        return resp
    raise Http404


@require_POST
def simulation_delete(request, pk):
    sim = get_object_or_404(Simulation, pk=pk)
    g = sim.geometry
    sim.emu_file.delete(save=False)
    sim.fea_file.delete(save=False)
    sim.delete()
    return redirect(g)


@require_POST
def sweep_create(request, pk):
    """
    Серия квазистатических состояний при росте давления в ЛЖ (p_ПЖ = p_ratio·p_ЛЖ):
    кривая «давление -- объём» пассивного наполнения, рассчитанная эмулятором.
    """
    g = get_object_or_404(Geometry, pk=pk)
    form = SweepForm(request.POST)
    if not form.is_valid():
        return geometry_detail(request, pk, sweep_form=form)
    sw = form.save(commit=False)
    sw.geometry = g
    geom = S.load_npz(g.file.path)
    S.prepare_graph(g)
    ps = np.linspace(sw.p_from, sw.p_to, sw.n_points)
    t0 = time.perf_counter()
    pr, vl, vr, um = [0.0], [g.v_lv0_ml], [g.v_rv0_ml], [0.0]
    for p in ps:
        params = [sw.mu, sw.kf, sw.ks, float(p), sw.p_ratio, sw.k_epi, sw.k_base]
        u, _ = S.run_emulator(g, params)
        st = S.field_stats(geom, u, (g.v_lv0_ml, g.v_rv0_ml))
        pr.append(float(p)); vl.append(st["v_lv_ml"]); vr.append(st["v_rv_ml"])
        um.append(st["u_max_mm"])
    sw.total_time_s = time.perf_counter() - t0
    sw.pressures, sw.v_lv_ml, sw.v_rv_ml, sw.u_max_mm = pr, vl, vr, um
    sw.save()
    return redirect(sw)


def sweep_detail(request, pk):
    sw = get_object_or_404(Sweep.objects.select_related("geometry"), pk=pk)
    rows = [{"p_lv": p, "p_rv": p * sw.p_ratio, "v_lv": a, "v_rv": b, "u": u}
            for p, a, b, u in zip(sw.pressures, sw.v_lv_ml, sw.v_rv_ml, sw.u_max_mm)]
    chart = {"p_lv": sw.pressures, "p_rv": [p * sw.p_ratio for p in sw.pressures],
             "v_lv": sw.v_lv_ml, "v_rv": sw.v_rv_ml}
    return render(request, "twin/sweep.html", {"sw": sw, "g": sw.geometry, "rows": rows,
                                               "chart": chart})


def sweep_download(request, pk):
    sw = get_object_or_404(Sweep, pk=pk)
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["p_lv_mmHg", "p_rv_mmHg", "v_lv_ml", "v_rv_ml", "u_max_mm"])
    for p, a, b, u in zip(sw.pressures, sw.v_lv_ml, sw.v_rv_ml, sw.u_max_mm):
        w.writerow([round(p, 3), round(p * sw.p_ratio, 3), round(a, 3), round(b, 3), round(u, 3)])
    resp = HttpResponse(out.getvalue(), content_type="text/csv; charset=utf-8")
    resp["Content-Disposition"] = f'attachment; filename="sweep_{sw.pk}.csv"'
    return resp

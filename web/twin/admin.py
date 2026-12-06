from django.contrib import admin

from .models import Geometry, Simulation, Sweep


@admin.register(Geometry)
class GeometryAdmin(admin.ModelAdmin):
    list_display = ("name", "n_nodes", "n_elements", "v_lv0_ml", "v_rv0_ml", "labels_ok", "created")
    search_fields = ("name", "source")


@admin.register(Simulation)
class SimulationAdmin(admin.ModelAdmin):
    list_display = ("id", "geometry", "p_lv", "p_ratio", "u_max_mm", "dv_lv", "err_rel_l2", "created")
    list_filter = ("geometry",)


@admin.register(Sweep)
class SweepAdmin(admin.ModelAdmin):
    list_display = ("id", "geometry", "p_from", "p_to", "n_points", "total_time_s", "created")
    list_filter = ("geometry",)

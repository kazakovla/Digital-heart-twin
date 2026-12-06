from django.urls import path

from . import views

app_name = "twin"
urlpatterns = [
    path("", views.index, name="index"),
    path("geometry/upload/", views.geometry_upload, name="geometry_upload"),
    path("geometry/<int:pk>/", views.geometry_detail, name="geometry"),
    path("geometry/<int:pk>/simulate/", views.simulate, name="simulate"),
    path("geometry/<int:pk>/sweep/", views.sweep_create, name="sweep_create"),
    path("geometry/<int:pk>/surface.json", views.geometry_surface, name="geometry_surface"),
    path("geometry/<int:pk>/delete/", views.geometry_delete, name="geometry_delete"),
    path("simulation/<int:pk>/", views.simulation_detail, name="simulation"),
    path("simulation/<int:pk>/fea/", views.simulation_fea, name="simulation_fea"),
    path("simulation/<int:pk>/field.json", views.simulation_field, name="simulation_field"),
    path("simulation/<int:pk>/download.<str:fmt>", views.simulation_download, name="simulation_download"),
    path("simulation/<int:pk>/delete/", views.simulation_delete, name="simulation_delete"),
    path("sweep/<int:pk>/", views.sweep_detail, name="sweep"),
    path("sweep/<int:pk>/download.csv", views.sweep_download, name="sweep_download"),
]

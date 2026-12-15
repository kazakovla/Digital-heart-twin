"""Generate the static heart 10 demo payload using this checkout's saved model and fields."""

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fem_core import ENDO_LV, boundary_edge_loops, cavity_volume_capped
from hss_model import HSSConfig, HeartSimSage
from train_hss import load_geometry_cache, make_globals

CASE = "10"
LOAD_INDEX = 0


def longitudinal_slice(xyz, elements, fem, gnn):
    """Intersect tetrahedra with a plane in the unloaded anatomical frame."""
    plane = np.median(xyz[:, 1])
    levels = np.unique(xyz[:, 1])
    index = np.searchsorted(levels, plane, side="right")
    plane = (levels[index - 1] + levels[index]) / 2
    offset = xyz[:, 1] - plane
    cuts = {}
    points, reference, prediction, triangles = [], [], [], []

    for tet in elements:
        if np.all(offset[tet] > 0) or np.all(offset[tet] < 0):
            continue
        polygon = []
        for a, b in combinations(sorted(map(int, tet)), 2):
            if (offset[a] > 0) == (offset[b] > 0):
                continue
            edge = (a, b)
            if edge not in cuts:
                fraction = offset[a] / (offset[a] - offset[b])
                cuts[edge] = len(points)
                for values, output in ((xyz, points), (fem, reference), (gnn, prediction)):
                    output.append(values[a] + fraction * (values[b] - values[a]))
            polygon.append(cuts[edge])

        projected = np.asarray([points[i] for i in polygon])[:, [0, 2]]
        relative = projected - projected.mean(axis=0)
        order = np.argsort(np.arctan2(relative[:, 1], relative[:, 0]))
        a, b, c, *tail = [polygon[i] for i in order]
        triangles.append((a, b, c))
        if tail:
            triangles.append((a, c, tail[0]))

    counts = Counter(
        tuple(sorted(edge))
        for triangle in triangles
        for edge in combinations(triangle, 2)
    )
    return {
        "base": rounded(np.asarray(points)[:, [0, 2]]),
        "fem": rounded(reference),
        "gnn": rounded(prediction),
        "triangles": triangles,
        "boundary": [edge for edge, count in counts.items() if count == 1],
    }


def rounded(values):
    return np.asarray(values, dtype=float).round(5).tolist()


def main():
    torch.set_num_threads(2)
    results = ROOT / "results"
    with np.load(ROOT / "data" / "geom" / f"geom_{CASE}.npz") as file:
        geom = dict(file)
    with np.load(ROOT / "data" / "fea" / f"fea_{CASE}.npz") as file:
        params = file["params"][LOAD_INDEX]
        fem = file["u"][LOAD_INDEX].astype(float)
    # The checked-in predictions use an object array for mixed mesh sizes.
    with np.load(results / "test_predictions.npz", allow_pickle=True) as file:
        index = np.flatnonzero(file["cases"] == CASE)[LOAD_INDEX]
        np.testing.assert_allclose(params, file["params"][index])
        gnn = np.asarray(file["u_pred"][index], dtype=float)

    checkpoint = torch.load(results / "hss_model.pt", map_location="cpu", weights_only=True)
    config = HSSConfig(**checkpoint["cfg"])
    model = HeartSimSage(config)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    report = json.loads((results / "hss_metrics.json").read_text(encoding="utf-8"))
    graph = load_geometry_cache(ROOT / "data" / "geom", CASE, config.k_neighbors, report["config"]["seed"])
    rotation = graph["R"]
    coords = geom["coords"].astype(float)
    xyz = (coords - coords.mean(axis=0)) @ rotation.T

    with torch.inference_mode():
        prediction = model(
            graph["node_feats"], graph["rel"], graph["strata"], graph["nb_idx"],
            make_globals(torch.from_numpy(params), graph["shape"]),
        ).numpy() * checkpoint["u_scale"]
    np.testing.assert_allclose(prediction @ rotation, gnn, atol=5e-5, rtol=1e-4)

    weights = [block.attn.last_attn.mean(dim=-1).numpy() for block in model.blocks]
    indices = graph["nb_idx"].numpy()
    strata = graph["strata"].numpy()
    slice_data = longitudinal_slice(xyz, geom["elements"], fem @ rotation.T, gnn @ rotation.T)
    # Three interior locations from left to right around the central slice.
    candidates = np.array([len(set(row)) == 5 for row in strata])
    nodes = []
    for lateral in (0, -23, 23):
        distance = np.linalg.norm(xyz - [lateral, np.median(xyz[:, 1]), 0], axis=1)
        node = int(np.argmin(np.where(candidates, distance, np.inf)))
        features = graph["node_feats"][node]
        nodes.append({
            "id": node,
            "point": rounded(xyz[node]),
            "features": {
                "position": rounded(features[11:14]),
                "fiber": rounded(features[:3]),
                "sheet": rounded(features[3:6]),
                "laplace": rounded(features[6:11]),
            },
            "displacement": rounded(prediction[node]),
            "neighbors": [
                {
                    "id": int(neighbor), "point": rounded(xyz[neighbor]),
                    "distance": round(float(np.linalg.norm(xyz[neighbor] - xyz[node])), 3),
                    "band": int(band),
                    "weights": [round(float(layer[node, slot]), 7) for layer in weights],
                }
                for slot, (neighbor, band) in enumerate(zip(indices[node], strata[node]))
            ],
        })

    left_faces = geom["faces"][geom["face_type"] == ENDO_LV]
    loops = boundary_edge_loops(left_faces)

    def lv_volume(displacement):
        return cavity_volume_capped(coords + displacement, left_faces, loops) / 1000

    payload = {
        "case": CASE,
        "meshNodes": len(coords),
        "pressureLv": float(params[3]),
        "pressureRv": float(params[3] * params[4]),
        "relativeError": float(np.linalg.norm(gnn - fem) / np.linalg.norm(fem)),
        "volumes": [lv_volume(0), lv_volume(fem), lv_volume(gnn)],
        "speed": [report["fea_solve_s"], report["hss_inference_full_mesh_s"]],
        "layers": config.n_layers,
        "heads": config.n_heads,
        "slice": slice_data,
        "nodes": nodes,
    }
    (ROOT / "docs" / "data" / "heart-10.json").write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()

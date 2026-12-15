# Heart 10 interactive demo

Serve this directory from GitHub Pages as `/docs` on the publishing branch. The page uses only local static assets and works under the repository's Pages URL prefix.

For local development, run `python -m http.server --directory docs 4173` from the repository root.

## Data and regeneration

`data/heart-10.json` is generated from the bundled heart 10 mesh, its first finite-element load case, the corresponding saved prediction, and the trained HeartSimSage checkpoint. The exporter checks that rerunning the model reproduces the saved displacement field. It records the actual neighbor indices, distance strata, and head-averaged attention weights from each block for three example mesh nodes.

The comparison uses a longitudinal plane intersected with the unloaded tetrahedral mesh. The displays project that material section along the same anatomical axes, interpolate the section vertices along the displacement, and color each triangle by the magnitude of its interpolated 3D vector at the centroid. The error panel plots the displacement-vector difference on the FEM geometry. The slider interpolates one load case.

To refresh the payload, run `python docs/export_demo.py` from the repository root in an environment with NumPy, SciPy and PyTorch. The script uses the graph builder and model in `src/`.

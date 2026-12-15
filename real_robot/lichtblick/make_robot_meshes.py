#!/usr/bin/env python3
"""Simplified G1 meshes for the viewer: every visual mesh of the training model (cat/wholebody/robot.xml: G1 29 dof +
Dex3 hands) decimated to a fraction of its triangles, written as binary STL to g1_meshes/ (served by run.sh at
/g1_meshes, drawn by the executor's /g1_wb/robot markers). ~30 MB of Unitree STL -> a few MB.

  uv run --with fast-simplification --with numpy-stl python3 make_robot_meshes.py [--keep 0.1] [--meshes DIR]
"""
import argparse
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROBOT_XML = HERE.parents[1] / 'cat' / 'wholebody' / 'robot.xml'
MESHES = HERE.parents[3] / 'data' / 'third_party' / 'unitree_ros' / 'robots' / 'g1_description' / 'meshes'


def main():
    import fast_simplification
    from stl import mesh as stl_mesh
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep', type=float, default=0.1, help='fraction of the triangles to keep')
    ap.add_argument('--min-faces', type=int, default=400)
    ap.add_argument('--meshes', type=Path, default=MESHES)
    ap.add_argument('--out', type=Path, default=HERE / 'g1_meshes')
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)
    files = dict(re.findall(r'<mesh name="([^"]+)" file="assets/([^"]+)"', ROBOT_XML.read_text()))
    before = after = 0
    for name, file in sorted(files.items()):
        m = stl_mesh.Mesh.from_file(str(a.meshes / file))
        tri = m.vectors.reshape(-1, 3)
        points, faces = np.unique(tri.round(7), axis=0, return_inverse=True)
        faces = faces.reshape(-1, 3)
        n = len(faces)
        if n > a.min_faces:
            target = max(a.keep, a.min_faces / n)
            points, faces = fast_simplification.simplify(points.astype(np.float32), faces.astype(np.int32), target_reduction=1 - target)
        out = stl_mesh.Mesh(np.zeros(len(faces), dtype=stl_mesh.Mesh.dtype))
        out.vectors = points[faces]
        out.save(str(a.out / (name + '.stl')))
        before += n; after += len(faces)
    size = sum(p.stat().st_size for p in a.out.glob('*.stl'))
    print('%d meshes, %d -> %d triangles, %.1f MB in %s' % (len(files), before, after, size / 2 ** 20, a.out))


if __name__ == '__main__':
    main()

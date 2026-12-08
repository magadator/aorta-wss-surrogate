"""
mesh_features.py
-----------------
Vectorized (no per-face Python loops) geometry feature computation for
triangle surface meshes with tens of thousands of cells:

  - per-vertex outward normals (area-weighted face normal average)
  - node-graph edges (for GNN message passing over mesh vertices)
  - cell adjacency (pairs of triangles sharing an edge, for a per-cell
    physics smoothness prior)
"""

from __future__ import annotations
import numpy as np


def compute_vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals. points (N,3), faces (F,3) -> (N,3)."""
    v0 = points[faces[:, 0]]
    v1 = points[faces[:, 1]]
    v2 = points[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)  # magnitude ~ 2*area

    vert_normals = np.zeros_like(points)
    np.add.at(vert_normals, faces[:, 0], face_normals)
    np.add.at(vert_normals, faces[:, 1], face_normals)
    np.add.at(vert_normals, faces[:, 2], face_normals)

    norms = np.linalg.norm(vert_normals, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vert_normals / norms


def build_node_edge_index(faces: np.ndarray) -> np.ndarray:
    """Unique undirected mesh edges from triangles, returned bidirectional
    as (2, 2E) int64 for use as a PyG edge_index."""
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = np.concatenate([e01, e12, e20], axis=0)
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    bidir = np.concatenate([edges, edges[:, ::-1]], axis=0)
    return bidir.T.astype(np.int64)  # (2, 2E)


def build_cell_adjacency(faces: np.ndarray) -> np.ndarray:
    """Pairs of triangle indices that share a mesh edge, as (2, 2A) int64
    (bidirectional), for a cell-level smoothness prior on predicted TASS."""
    F = faces.shape[0]
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = np.concatenate([e01, e12, e20], axis=0)          # (3F, 2)
    edges = np.sort(edges, axis=1)
    face_id = np.tile(np.arange(F), 3)                        # (3F,)

    # Sort by edge so that shared edges become adjacent rows.
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges_sorted = edges[order]
    face_sorted = face_id[order]

    same_as_next = np.all(edges_sorted[:-1] == edges_sorted[1:], axis=1)
    idx = np.nonzero(same_as_next)[0]
    # Guard against non-manifold edges shared by >2 faces: only take the
    # immediate pair, extra sharers are rare in these meshes and are simply
    # not all pairwise-connected (harmless for a smoothness prior).
    f_a = face_sorted[idx]
    f_b = face_sorted[idx + 1]

    pairs = np.stack([f_a, f_b], axis=1)
    bidir = np.concatenate([pairs, pairs[:, ::-1]], axis=0)
    return bidir.T.astype(np.int64)  # (2, 2A)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from vtk_io import read_vtk_polydata
    import time

    p = read_vtk_polydata(sys.argv[1])
    t0 = time.time()
    n = compute_vertex_normals(p.points, p.polygons)
    e = build_node_edge_index(p.polygons)
    c = build_cell_adjacency(p.polygons)
    print(f"normals {n.shape} edges {e.shape} cell_adj {c.shape} in {time.time()-t0:.2f}s")

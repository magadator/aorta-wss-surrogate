"""
vtk_io.py
---------
Minimal, dependency-free reader/writer for legacy ASCII VTK POLYDATA files
of the kind produced by TASS (points + triangle POLYGONS + CELL_DATA scalars
such as ssx_avg, ssy_avg, ssz_avg, TASS).

We don't use `vtk`/`pyvista` here on purpose: the files are a simple,
well-defined text grammar and a hand-rolled tokenizer is fast and has zero
extra dependencies for the HPC side of things.

Reading is done via a flat whitespace-token stream (numbers can wrap across
lines in legacy VTK, so we never assume "N values == N lines").
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from dataclasses import dataclass, field


class _TokenStream:
    """Sequential access over the whitespace-split tokens of a text file."""

    def __init__(self, text: str):
        self.tokens = text.split()
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def next(self) -> str:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def next_int(self) -> int:
        return int(self.next())

    def next_float(self) -> float:
        return float(self.next())

    def advance_past(self, *keywords: str):
        """Advance until the token stream is positioned right after a token
        equal to one of `keywords` (case-insensitive). Returns the keyword
        found. Raises if EOF reached first."""
        while self.i < len(self.tokens):
            tok = self.tokens[self.i]
            self.i += 1
            if tok.upper() in keywords:
                return tok.upper()
        raise ValueError(f"Reached EOF looking for one of {keywords}")


@dataclass
class VtkPolyData:
    points: np.ndarray                      # (N, 3) float64
    polygons: np.ndarray                     # (F, 3) int64  -- triangles only
    cell_scalars: dict = field(default_factory=dict)   # name -> (F,) float64
    point_scalars: dict = field(default_factory=dict)  # name -> (N,) float64

    @property
    def n_points(self):
        return self.points.shape[0]

    @property
    def n_cells(self):
        return self.polygons.shape[0]


def read_vtk_polydata(path) -> VtkPolyData:
    """Read a legacy ASCII VTK POLYDATA file (triangles only).

    Supports POINTS, POLYGONS, and CELL_DATA/POINT_DATA SCALARS blocks.
    Anything else (NORMALS, FIELD, etc.) is ignored.
    """
    path = Path(path)
    text = path.read_text()
    ts = _TokenStream(text)

    if "ASCII" not in text.upper():
        raise ValueError(f"{path}: only ASCII legacy VTK is supported")
    if "POLYDATA" not in text.upper():
        raise ValueError(f"{path}: only DATASET POLYDATA is supported")

    points = None
    polygons = None
    cell_scalars = {}
    point_scalars = {}

    n_points = n_cells = None
    section = None  # "POINT_DATA" or "CELL_DATA" -- governs where SCALARS go

    while ts.i < len(ts.tokens):
        tok = ts.next()
        TOK = tok.upper()

        if TOK == "POINTS":
            n_points = ts.next_int()
            ts.next()  # dtype token (e.g. "float")
            vals = [ts.next_float() for _ in range(n_points * 3)]
            points = np.asarray(vals, dtype=np.float64).reshape(n_points, 3)

        elif TOK == "POLYGONS":
            n_cells = ts.next_int()
            _total_ints = ts.next_int()
            polys = []
            for _ in range(n_cells):
                k = ts.next_int()
                verts = [ts.next_int() for _ in range(k)]
                if k != 3:
                    # Fan-triangulate any non-triangular face defensively.
                    for j in range(1, k - 1):
                        polys.append([verts[0], verts[j], verts[j + 1]])
                else:
                    polys.append(verts)
            polygons = np.asarray(polys, dtype=np.int64)

        elif TOK == "POINT_DATA":
            section = "POINT_DATA"
            ts.next_int()  # count, should equal n_points

        elif TOK == "CELL_DATA":
            section = "CELL_DATA"
            ts.next_int()  # count, should equal n_cells

        elif TOK == "SCALARS":
            name = ts.next()
            ts.next()  # dtype
            # optional "numComp" integer may follow; peek to check
            if ts.peek() is not None and ts.peek().isdigit():
                ts.next()
            # next token should be LOOKUP_TABLE <name>
            kw = ts.next()
            if kw.upper() != "LOOKUP_TABLE":
                raise ValueError(f"{path}: expected LOOKUP_TABLE after SCALARS {name}")
            ts.next()  # table name
            n = n_points if section == "POINT_DATA" else n_cells
            if n is None:
                raise ValueError(f"{path}: SCALARS {name} appeared before POINTS/POLYGONS count known")
            vals = np.asarray([ts.next_float() for _ in range(n)], dtype=np.float64)
            if section == "POINT_DATA":
                point_scalars[name] = vals
            else:
                cell_scalars[name] = vals

        # VECTORS / NORMALS / FIELD / other keywords are simply skipped;
        # their payload will be consumed as plain tokens by the loop above
        # only if we explicitly handle them, so we leave them alone here.

    if points is None:
        raise ValueError(f"{path}: no POINTS section found")
    if polygons is None:
        raise ValueError(f"{path}: no POLYGONS section found")

    return VtkPolyData(points=points, polygons=polygons,
                        cell_scalars=cell_scalars, point_scalars=point_scalars)


def write_vtk_polydata(path, points: np.ndarray, polygons: np.ndarray,
                        cell_scalars: dict | None = None,
                        point_scalars: dict | None = None,
                        header: str = "vtk output"):
    """Write a legacy ASCII VTK POLYDATA file (triangles).

    cell_scalars / point_scalars: dict of name -> (F,)/(N,) array.
    """
    points = np.asarray(points, dtype=np.float64)
    polygons = np.asarray(polygons, dtype=np.int64)
    n_points = points.shape[0]
    n_cells = polygons.shape[0]

    lines = []
    lines.append("# vtk DataFile Version 3.0")
    lines.append(header)
    lines.append("ASCII")
    lines.append("DATASET POLYDATA")
    lines.append(f"POINTS   {n_points} float")
    for p in points:
        lines.append(f"  {p[0]: .10e}  {p[1]: .10e}  {p[2]: .10e}")

    lines.append(f"POLYGONS      {n_cells}    {n_cells * 4}")
    for f in polygons:
        lines.append(f"3      {f[0]}      {f[1]}      {f[2]}")

    if cell_scalars:
        lines.append(f"CELL_DATA   {n_cells}")
        for name, vals in cell_scalars.items():
            vals = np.asarray(vals, dtype=np.float64)
            assert vals.shape[0] == n_cells, f"{name}: expected {n_cells} values, got {vals.shape[0]}"
            lines.append(f"SCALARS {name} double")
            lines.append("LOOKUP_TABLE default")
            for v in vals:
                lines.append(f"{v:.10e}")

    if point_scalars:
        lines.append(f"POINT_DATA   {n_points}")
        for name, vals in point_scalars.items():
            vals = np.asarray(vals, dtype=np.float64)
            assert vals.shape[0] == n_points, f"{name}: expected {n_points} values, got {vals.shape[0]}"
            lines.append(f"SCALARS {name} double")
            lines.append("LOOKUP_TABLE default")
            for v in vals:
                lines.append(f"{v:.10e}")

    Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys
    p = read_vtk_polydata(sys.argv[1])
    print(f"points={p.n_points} cells={p.n_cells}")
    print("cell_scalars:", {k: v.shape for k, v in p.cell_scalars.items()})
    print("point_scalars:", {k: v.shape for k, v in p.point_scalars.items()})

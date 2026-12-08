"""
case_index.py
-------------
Understands the TASS filename convention and scans a directory of raw VTK
files into a manifest of "cases", so that adding new files automatically
grows the dataset -- no manual registration needed.

Filename convention (case-insensitive on the constriction label):

    {constriction}_vel{velocity}_{geometry}.vtk

    constriction : "no_constriction" | "constriction_{P}pct"   (P = 0,30,60,90,...)
    velocity     : the actual files on disk write the decimal point of the
                   velocity as an extra underscore, NOT a literal ".", e.g.
                   "vel0_5" means 0.5 and "vel1_5" (3 underscore-separated
                   tokens incl. geometry) means 1.5. When velocity has no
                   fractional part, "vel1_5.vtk" means velocity=1, geometry=5
                   (only 2 tokens). A literal decimal point ("vel1.5_7.vtk")
                   is also still accepted for robustness.
    geometry     : integer geometry id, e.g. 1..7

Examples:
    no_constriction_vel1_1.vtk          -> constriction_pct=0,  velocity=1.0, geometry=1
    no_constriction_vel1_5.vtk          -> constriction_pct=0,  velocity=1.0, geometry=5
    constriction_30pct_vel0_5_7.vtk     -> constriction_pct=30, velocity=0.5, geometry=7
    constriction_30pct_vel1_5_7.vtk     -> constriction_pct=30, velocity=1.5, geometry=7
    constriction_30pct_vel1.5_7.vtk     -> constriction_pct=30, velocity=1.5, geometry=7

IMPORTANT: this used to require a literal "." for a fractional velocity, so
every vel0_5_* and vel1_5_* file (everything except the vel=1.0 series) was
silently skipped by scan_cases -- 2/3 of the dataset never reached training.
See the case_index.py test at the bottom of this file / the surrogate repo
history for the underlying investigation.
"""

from __future__ import annotations
import re
from pathlib import Path
from dataclasses import dataclass

_PATTERN = re.compile(
    r"^(?P<constriction>no_?constriction|constriction_(?P<pct>\d+)pct)"
    r"_vel(?P<vel_int>\d+)(?:[._](?P<vel_frac>\d+))?"
    r"_(?P<geom>\d+)"
    r"\.vtk$",
    re.IGNORECASE,
)


@dataclass
class Case:
    path: Path
    name: str            # case id, e.g. "constriction_30pct_vel1_1"
    constriction_pct: float
    velocity: float
    geometry: int


def parse_case_filename(filename: str) -> Case | None:
    """Return a Case for a well-formed TASS filename, or None if it doesn't
    match the naming convention (such files are skipped with a warning by
    scan_cases, rather than crashing the whole pipeline)."""
    m = _PATTERN.match(Path(filename).name)
    if not m:
        return None
    pct = float(m.group("pct")) if m.group("pct") is not None else 0.0
    vel_str = m.group("vel_int")
    if m.group("vel_frac") is not None:
        vel_str = f"{m.group('vel_int')}.{m.group('vel_frac')}"
    return Case(
        path=Path(filename),
        name=Path(filename).stem,
        constriction_pct=pct,
        velocity=float(vel_str),
        geometry=int(m.group("geom")),
    )


def scan_cases(raw_dir) -> list[Case]:
    """Scan a directory for *.vtk files matching the naming convention.
    Returns cases sorted by (geometry, constriction_pct, velocity) so that
    dataset splits/printouts are stable and readable."""
    raw_dir = Path(raw_dir)
    cases = []
    for f in sorted(raw_dir.glob("*.vtk")):
        c = parse_case_filename(f.name)
        if c is None:
            print(f"  [skip] {f.name}: does not match "
                  f"'{{no_constriction|constriction_Npct}}_vel{{V}}_{{geom}}.vtk'")
            continue
        c.path = f
        cases.append(c)
    cases.sort(key=lambda c: (c.geometry, c.constriction_pct, c.velocity))
    return cases


if __name__ == "__main__":
    import sys
    cases = scan_cases(sys.argv[1] if len(sys.argv) > 1 else "data/raw_vtk")
    print(f"{len(cases)} case(s) found:")
    for c in cases:
        print(f"  {c.name:35s} geom={c.geometry} vel={c.velocity} constriction={c.constriction_pct}%")

"""Electric field at a point from fixed point charges, and its projection onto a bond.

Branch D measures the field an active site exerts on a probe bond (the C=O of bound
19-nortestosterone in KSI). The experimental observable is the ensemble-average field
*projected onto that bond*, from vibrational Stark effect spectroscopy.

Conventions, stated once because a sign error here looks like a huge numerical error:

* The field is the Coulomb field of every charge **outside the probe molecule**; the
  probe's own charges are excluded (they do not Stark-shift their own bond).
* :func:`bond_field` projects onto the unit vector from the first atom to the second
  (``C -> O`` when called with the carbon first), and returns the signed projection.
  Callers that compare with experiment should compare magnitudes and keep the sign as a
  diagnostic: which direction a paper projects onto is rarely stated unambiguously.
* Units are MV/cm throughout, the unit used in the vibrational Stark literature.
  ``1 V/A = 100 MV/cm``, and a charge of 1 e at 1 A gives 14.3996 V/A.

The sum is truncated at ``cutoff_A``; there is no Ewald treatment. For a periodic box the
truncation is an approximation, so :func:`field_vs_cutoff` reports the field at several
cutoffs and the run records that as its convergence diagnostic. Charges inside a cutoff
are summed exactly, with no switching function, and whole residues are **not** kept
together, so a cutoff that cuts through a charged group leaves a spurious net charge in
the sphere: compare across cutoffs rather than trusting one.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

#: Coulomb constant in V*A/e, i.e. the potential 1 A from a charge of 1 e.
COULOMB_V_A_PER_E: float = 14.399645
#: 1 V/A in MV/cm.
MV_CM_PER_V_A: float = 100.0


def coulomb_field(
    positions_A: np.ndarray,
    charges_e: np.ndarray,
    probe_A: np.ndarray,
    cutoff_A: float | None = None,
    box_A: np.ndarray | None = None,
) -> np.ndarray:
    """Field vector (MV/cm) at ``probe_A`` from the given charges.

    ``positions_A`` is (n, 3) in Angstrom, ``charges_e`` is (n,) in elementary charges;
    both must already exclude the probe molecule's own atoms. ``cutoff_A`` drops charges
    further away than that. ``box_A`` (3,) applies the minimum-image convention of an
    orthorhombic box; pass ``None`` for a non-periodic structure.
    """
    pos = np.asarray(positions_A, dtype=float)
    chg = np.asarray(charges_e, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must be (n, 3), got {pos.shape}")
    if chg.shape != (pos.shape[0],):
        raise ValueError(f"charges must be (n,), got {chg.shape} for {pos.shape[0]} atoms")
    d = pos - np.asarray(probe_A, dtype=float)
    if box_A is not None:
        box = np.asarray(box_A, dtype=float)
        if box.shape != (3,) or np.any(box <= 0):
            raise ValueError(f"box must be 3 positive lengths, got {box_A!r}")
        d -= box * np.round(d / box)
    r = np.linalg.norm(d, axis=1)
    keep = r > 1e-9
    if cutoff_A is not None:
        keep &= r <= float(cutoff_A)
    if not np.any(keep):
        return np.zeros(3)
    d, r, chg = d[keep], r[keep], chg[keep]
    # Field at the probe points from the charge towards the probe: -d/r for a positive q.
    field_v_per_A = -COULOMB_V_A_PER_E * np.sum((chg / r**3)[:, None] * d, axis=0)
    return field_v_per_A * MV_CM_PER_V_A


def orthorhombic_box_A(box_vectors: Any) -> np.ndarray:
    """Box lengths of an **orthorhombic** OpenMM box, in Angstrom.

    Raises if the box is triclinic. This matters: the repo solvates into rhombic
    dodecahedra, whose OpenMM-reduced vectors have non-zero off-diagonals, and applying an
    orthorhombic minimum image to one maps distant atoms to within a fraction of an
    Angstrom of the probe. That produced a field of 5300 MV/cm against a measured 144
    before this check existed.
    """
    from openmm import unit

    try:
        box = np.asarray(box_vectors.value_in_unit(unit.angstrom), dtype=float)
    except AttributeError:
        box = np.asarray(
            [[float(c.value_in_unit(unit.angstrom)) for c in v] for v in box_vectors], dtype=float
        )
    if box.shape != (3, 3):
        raise ValueError(f"expected 3 box vectors, got shape {box.shape}")
    if not np.allclose(box, np.diag(np.diag(box)), atol=1e-6):
        raise ValueError(
            "box is triclinic (non-zero off-diagonal vectors); the minimum-image "
            "convention here is orthorhombic only. Switch the minimum image off and use a "
            "cutoff smaller than the probe's distance to the box boundary."
        )
    return np.diag(box).copy()


def distance_to_boundary_A(positions_A: np.ndarray, probe_A: np.ndarray) -> float:
    """Smallest distance from ``probe_A`` to the bounding box of ``positions_A``.

    A cutoff larger than this reaches past the edge of the simulated coordinates, where
    there is vacuum rather than solvent, so the sum silently loses screening charge.
    """
    pos = np.asarray(positions_A, float)
    probe = np.asarray(probe_A, float)
    return float(np.min(np.concatenate([probe - pos.min(axis=0), pos.max(axis=0) - probe])))


def bond_unit_vector(positions_A: np.ndarray, first: int, second: int) -> np.ndarray:
    """Unit vector from atom ``first`` to atom ``second``."""
    v = np.asarray(positions_A, dtype=float)[second] - np.asarray(positions_A, dtype=float)[first]
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError(f"atoms {first} and {second} coincide")
    return v / n


def bond_field(
    positions_A: np.ndarray,
    charges_e: np.ndarray,
    probe_indices: Sequence[int],
    first: int,
    second: int,
    cutoff_A: float | None = None,
    box_A: np.ndarray | None = None,
) -> dict[str, float]:
    """Field projected onto the ``first -> second`` bond, at the bond midpoint.

    ``probe_indices`` are the atoms of the probe molecule, excluded from the sum (``first``
    and ``second`` must be among them). Returns the signed projection
    (``projection_MV_cm``), its magnitude, and the field magnitude at the midpoint.
    """
    pos = np.asarray(positions_A, dtype=float)
    probe = np.asarray(sorted(set(int(i) for i in probe_indices)), dtype=int)
    for idx in (first, second):
        if idx not in probe:
            raise ValueError(f"bond atom {idx} is not in probe_indices")
    mask = np.ones(len(pos), dtype=bool)
    mask[probe] = False
    midpoint = 0.5 * (pos[first] + pos[second])
    field = coulomb_field(pos[mask], np.asarray(charges_e, float)[mask], midpoint, cutoff_A, box_A)
    axis = bond_unit_vector(pos, first, second)
    proj = float(np.dot(field, axis))
    return {
        "projection_MV_cm": proj,
        "magnitude_MV_cm": abs(proj),
        "total_field_MV_cm": float(np.linalg.norm(field)),
        "bond_length_A": float(np.linalg.norm(pos[second] - pos[first])),
    }


def field_vs_cutoff(
    positions_A: np.ndarray,
    charges_e: np.ndarray,
    probe_indices: Sequence[int],
    first: int,
    second: int,
    cutoffs_A: Sequence[float],
    box_A: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """:func:`bond_field` at several cutoffs: the truncation convergence diagnostic."""
    cuts = [float(c) for c in cutoffs_A]
    vals = [
        bond_field(positions_A, charges_e, probe_indices, first, second, c, box_A)[
            "projection_MV_cm"
        ]
        for c in cuts
    ]
    return {"cutoffs_A": cuts, "projection_MV_cm": vals}


__all__ = [
    "COULOMB_V_A_PER_E",
    "MV_CM_PER_V_A",
    "bond_field",
    "bond_unit_vector",
    "coulomb_field",
    "distance_to_boundary_A",
    "field_vs_cutoff",
    "orthorhombic_box_A",
]

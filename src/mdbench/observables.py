"""What each results row measures: ``observable`` and ``units`` from branch, level and system.

The ``system`` string of a row stays the grouping key (``ala2.dG.alphaR``); this table says
what it means. A runner may set both columns itself; otherwise the CLI looks them up here.
A row that matches nothing is refused, so a new observable has to be named on purpose.
"""

from __future__ import annotations

import re

# (branch, level pattern, system pattern, observable, units); the first match wins.
_TABLE: tuple[tuple[str, str, str, str, str], ...] = (
    ("a", r".*", r"(cb7|t4l)_.+", "binding_free_energy", "kcal/mol"),
    ("b", r".*", r".*_cumoverlap_k\d+", "cumulative_overlap", "dimensionless"),
    ("b", r".*", r".*_overlap_max", "max_mode_overlap", "dimensionless"),
    ("b", r".*", r".*_bfactor_pearson", "bfactor_pearson_r", "dimensionless"),
    ("b", r".*", r".*_frac_reached_closed", "fraction_reached_closed", "dimensionless"),
    ("b", r".*", r".*_min_rmsd_to_closed_A", "min_rmsd_to_closed", "angstrom"),
    ("c", r".*", r"ala2\.pop\..+", "population", "dimensionless"),
    ("c", r".*", r"ala2\.dG\..+", "free_energy_difference", "kcal/mol"),
    ("c", r".*", r"ala2\.(phi|psi)\..+", "dihedral_angle", "degree"),
    # At L0 this is a difference of minimised energies: no entropy, so not a free energy.
    ("c", r"L0", r"adk_apo_dG_closed_open", "minimised_energy_difference", "kJ/mol"),
    ("c", r".*", r"adk_apo_dG_closed_open", "free_energy_difference", "kJ/mol"),
    ("c", r".*", r"adk_apo_p_closed", "population", "dimensionless"),
    ("c", r".*", r"adk_.*theta_(nmp|lid)(_mean)?", "domain_angle", "degree"),
    ("z", r".*", r".*", "selftest_value", "dimensionless"),
)


def lookup(branch: str, level: str, system: str) -> tuple[str, str] | None:
    """``(observable, units)`` of a row, or ``None`` if the table does not know it."""
    for b, lv, pattern, observable, units in _TABLE:
        if b == branch and re.fullmatch(lv, level) and re.fullmatch(pattern, system):
            return observable, units
    return None


__all__ = ["lookup"]

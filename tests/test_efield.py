"""Analytic checks of the point-charge field engine (``mdbench.engines.efield``)."""

from __future__ import annotations

import numpy as np
import pytest

from mdbench.engines import efield


def test_single_charge_matches_coulombs_law():
    """A charge of +1 e at 2 A gives 14.3996/4 V/A, pointing away from the charge."""
    f = efield.coulomb_field(np.array([[0.0, 0.0, 0.0]]), np.array([1.0]), np.array([2.0, 0, 0]))
    expected = efield.COULOMB_V_A_PER_E / 4.0 * efield.MV_CM_PER_V_A
    assert f[0] == pytest.approx(expected, rel=1e-12)
    assert f[1:] == pytest.approx([0.0, 0.0], abs=1e-12)
    # A negative charge pulls the field back towards itself.
    g = efield.coulomb_field(np.array([[0.0, 0.0, 0.0]]), np.array([-1.0]), np.array([2.0, 0, 0]))
    assert g[0] == pytest.approx(-expected, rel=1e-12)


def test_superposition_and_cancellation():
    """Two equal charges either side of the probe cancel; opposite charges add.

    With +q at -x and -q at +x, both fields at the origin point towards +x (away from the
    positive charge, towards the negative one), so they reinforce.
    """
    pos = np.array([[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0]])
    probe = np.zeros(3)
    same = efield.coulomb_field(pos, np.array([0.5, 0.5]), probe)
    assert same == pytest.approx(np.zeros(3), abs=1e-12)
    opposite = efield.coulomb_field(pos, np.array([0.5, -0.5]), probe)
    one = efield.COULOMB_V_A_PER_E * 0.5 / 1.5**2 * efield.MV_CM_PER_V_A
    assert opposite[0] == pytest.approx(2 * one, rel=1e-12)
    assert opposite[1:] == pytest.approx([0.0, 0.0], abs=1e-12)


def test_cutoff_drops_distant_charges():
    pos = np.array([[2.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    chg = np.array([1.0, -1.0])
    near = efield.coulomb_field(pos, chg, np.zeros(3), cutoff_A=5.0)
    both = efield.coulomb_field(pos, chg, np.zeros(3))
    assert near[0] != pytest.approx(both[0])
    only_near = efield.coulomb_field(pos[:1], chg[:1], np.zeros(3))
    assert near == pytest.approx(only_near, rel=1e-12)
    assert efield.coulomb_field(pos, chg, np.zeros(3), cutoff_A=1.0) == pytest.approx(np.zeros(3))


def test_minimum_image_uses_the_nearer_copy():
    """In a 10 A box a charge at x = 9 acts from -1 A, not +9 A."""
    pos = np.array([[9.0, 0.0, 0.0]])
    box = np.array([10.0, 10.0, 10.0])
    periodic = efield.coulomb_field(pos, np.array([1.0]), np.zeros(3), 5.0, box_A=box)
    with pytest.raises(ValueError, match="cutoff"):  # beyond half the box: images are ambiguous
        efield.coulomb_field(pos, np.array([1.0]), np.zeros(3), 5.1, box_A=box)
    image = efield.coulomb_field(np.array([[-1.0, 0.0, 0.0]]), np.array([1.0]), np.zeros(3))
    assert periodic == pytest.approx(image, rel=1e-12)


def test_bond_field_projection_sign_and_exclusion():
    """A positive charge beyond the O end gives a negative C->O projection.

    Geometry: C at the origin, O at +1.23 A on x (a carbonyl bond length), a +1 e charge
    further along +x. Its field at the bond midpoint points back towards -x, so the
    projection onto the C->O axis (+x) is negative. The probe's own charges must not
    contribute: giving them large values must not change the answer.
    """
    pos = np.array([[0.0, 0.0, 0.0], [1.23, 0.0, 0.0], [5.0, 0.0, 0.0]])
    charges = np.array([0.5, -0.5, 1.0])
    out = efield.bond_field(pos, charges, probe_indices=[0, 1], first=0, second=1)
    r = 5.0 - 0.615
    expected = -efield.COULOMB_V_A_PER_E / r**2 * efield.MV_CM_PER_V_A
    assert out["projection_MV_cm"] == pytest.approx(expected, rel=1e-12)
    assert out["magnitude_MV_cm"] == pytest.approx(abs(expected), rel=1e-12)
    assert out["bond_length_A"] == pytest.approx(1.23, rel=1e-12)
    loud = efield.bond_field(
        pos, np.array([99.0, -99.0, 1.0]), probe_indices=[0, 1], first=0, second=1
    )
    assert loud["projection_MV_cm"] == pytest.approx(expected, rel=1e-12)
    # Reversing the bond direction flips the sign but not the magnitude.
    rev = efield.bond_field(pos, charges, probe_indices=[0, 1], first=1, second=0)
    assert rev["projection_MV_cm"] == pytest.approx(-expected, rel=1e-12)
    assert rev["magnitude_MV_cm"] == pytest.approx(abs(expected), rel=1e-12)


def test_field_vs_cutoff_is_monotonic_for_one_charge_shell():
    pos = np.array([[0.0, 0.0, 0.0], [1.23, 0.0, 0.0], [5.0, 0.0, 0.0], [12.0, 0.0, 0.0]])
    chg = np.array([0.0, 0.0, 1.0, 1.0])
    out = efield.field_vs_cutoff(pos, chg, [0, 1], 0, 1, [2.0, 8.0, 20.0])
    assert out["cutoffs_A"] == [2.0, 8.0, 20.0]
    assert out["projection_MV_cm"][0] == pytest.approx(0.0, abs=1e-12)
    assert out["projection_MV_cm"][1] < 0
    assert out["projection_MV_cm"][2] < out["projection_MV_cm"][1]


def test_rejects_malformed_input():
    with pytest.raises(ValueError, match="positions"):
        efield.coulomb_field(np.zeros((2, 2)), np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError, match="charges"):
        efield.coulomb_field(np.zeros((2, 3)), np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="box"):
        efield.coulomb_field(np.zeros((1, 3)), np.zeros(1), np.ones(3), box_A=[1.0, -2.0, 3.0])
    with pytest.raises(ValueError, match="not in probe_indices"):
        efield.bond_field(np.zeros((3, 3)), np.zeros(3), probe_indices=[0], first=0, second=2)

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


def _dipole_free_cell(box, seed=3, n=6):
    """A neutral, dipole-free set of charges, so a direct lattice sum is unconditionally
    comparable with Ewald's conducting-boundary convention."""
    rng = np.random.default_rng(seed)
    centre = 0.5 * np.asarray(box, float).sum(0)
    half = rng.uniform(1.0, 14.0, (n, 3))
    q = rng.normal(0.0, 1.0, n)
    q -= q.mean()
    return np.vstack([half, 2 * centre - half]), np.concatenate([q, q])


def _direct_lattice_field(pos, q, point, box, n_shell):
    """Field at ``point`` by summing images directly, over a sphere of ``n_shell`` cells."""
    from mdbench.engines.efield import COULOMB_V_A_PER_E

    box = np.asarray(box, float)
    out = np.zeros(3)
    for i in range(-n_shell, n_shell + 1):
        for j in range(-n_shell, n_shell + 1):
            for k in range(-n_shell, n_shell + 1):
                if i * i + j * j + k * k > n_shell * n_shell:
                    continue
                d = point - (pos + np.array([i, j, k], float) @ box)
                r = np.linalg.norm(d, axis=1)
                out += np.sum((q / r**3)[:, None] * d, axis=0)
    return COULOMB_V_A_PER_E * out


@pytest.mark.parametrize(
    "box",
    [
        np.diag([20.0, 20.0, 20.0]),
        np.array([[20.0, 0.0, 0.0], [3.0, 19.0, 0.0], [-2.0, 4.0, 18.0]]),  # triclinic
    ],
    ids=["cubic", "triclinic"],
)
def test_ewald_field_matches_a_direct_lattice_sum(box):
    """The whole point of Ewald here: no cutoff, and it must equal the explicit sum."""
    from mdbench.engines.efield import ewald_field

    pos, q = _dipole_free_cell(box, seed=11, n=5)
    point = np.array([6.3, 12.7, 8.1])
    got = ewald_field(pos, q, point, box, alpha_inv_A=0.35, k_max=14)
    want = _direct_lattice_field(pos, q, point, box, 20)
    assert np.allclose(got, want, atol=2e-5), f"{got} != {want}"


def test_ewald_field_does_not_depend_on_its_splitting_parameters():
    """alpha and k_max divide the sum between real and reciprocal space; the total is fixed.

    alpha has a floor: the real-space part is cut at half the box, so the damped tail has to
    have died by then. At alpha = 0.2 with this 20 A box, erfc(0.2 * 10) = 4.7e-3 of that part
    is still being thrown away, and the answer moves - which the last assertion pins down, so
    that a future default cannot drift below the floor unnoticed.
    """
    from mdbench.engines.efield import ewald_field

    box = np.diag([20.0, 20.0, 20.0])
    pos, q = _dipole_free_cell(box)
    point = np.array([7.0, 9.0, 11.0])
    ref = ewald_field(pos, q, point, box, 0.35, 14)
    for alpha, k_max in ((0.30, 12), (0.40, 16), (0.45, 18)):
        got = ewald_field(pos, q, point, box, alpha, k_max)
        assert np.allclose(got, ref, atol=1e-4), f"alpha={alpha}: {got} != {ref}"
    too_soft = ewald_field(pos, q, point, box, 0.20, 10)
    assert not np.allclose(too_soft, ref, atol=1e-4)


def test_ewald_field_of_a_charged_cell_is_rejected_by_neutrality_of_the_remainder():
    """A probe's own charges leave the sum by subtraction, not by masking.

    Masking would be wrong: the reciprocal part is one sum over the cell, so a masked charge
    is still inside it. With only probe charges present the two sums cancel exactly.
    """
    from mdbench.engines.efield import bond_field_ewald

    box = np.diag([20.0, 20.0, 20.0])
    pos = np.array([[8.0, 10.0, 10.0], [9.2, 10.0, 10.0], [10.4, 10.0, 10.0]])
    q = np.array([0.5, -0.5, 0.0])
    out = bond_field_ewald(pos, q, [0, 1, 2], 0, 1, box)
    assert abs(out["projection_MV_cm"]) < 1e-6
    assert abs(out["net_charge_summed_e"]) < 1e-9


def test_bond_field_ewald_excludes_only_the_probe():
    """With the probe removed by subtraction, what is left must match a direct sum."""
    from mdbench.engines.efield import MV_CM_PER_V_A, bond_field_ewald, bond_unit_vector

    box = np.diag([24.0, 24.0, 24.0])
    rest, q_rest = _dipole_free_cell(box, seed=5, n=4)
    probe = np.array([[11.0, 12.0, 12.0], [12.2, 12.0, 12.0]])
    pos = np.vstack([probe, rest])
    q = np.concatenate([[0.4, -0.4], q_rest])
    got = bond_field_ewald(pos, q, [0, 1], 0, 1, box, 0.35, 14)
    mid = 0.5 * (pos[0] + pos[1])
    want = _direct_lattice_field(rest, q_rest, mid, box, 20) * MV_CM_PER_V_A
    axis = bond_unit_vector(pos, 0, 1)
    assert got["projection_MV_cm"] == pytest.approx(float(np.dot(want, axis)), abs=2e-4)

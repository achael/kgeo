"""Tests for the Znajek-condition current normalization in Bfield_gen_power.

Checks:
  1. gen_power(p=0, n_I=0) reproduces monopoleA(C=1, omegafac=0.5) exactly.
  2. Field lines trail the rotation: B^phi/B^r < 0 above the equator for a > 0.
  3. isAbove=False flips B^r and B^phi but leaves B^theta unchanged.
  4. I_0 equals the Znajek condition written out by hand (= -pi a / r_+^2 at theta = pi/2).
"""
import numpy as np
import pytest
from kgeo.bfields import Bfield_gen_power, Bfield_monopoleA

SPINS = [0.01, 0.3, 0.5, 0.9, 0.998]
RADII = np.array([1.9, 2.5, 5.0, 20.0, 100.0])
TH_EQ = np.pi / 2


def outer_horizon(a):
    return 1 + np.sqrt(1 - a * a)


def radii_outside_horizon(a):
    return RADII[RADII > outer_horizon(a) + 1e-3]


@pytest.mark.parametrize("a", SPINS)
@pytest.mark.parametrize("th", [TH_EQ, np.pi / 3, 0.4])
def test_p0_nI0_matches_monopoleA(a, th):
    r = radii_outside_horizon(a)
    gen = Bfield_gen_power(a, r, th, 0, 0, True)
    mono = Bfield_monopoleA(a, r, th, C=1, omegafac=0.5)
    for component_gen, component_mono in zip(gen[:3], mono[:3]):
        np.testing.assert_allclose(component_gen, component_mono, rtol=1e-12)
    assert np.isclose(gen[3], mono[3])  # field-line angular velocity


@pytest.mark.parametrize("a", SPINS)
@pytest.mark.parametrize("p", [0, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("n_I", [-1.5, -0.5, 0, 0.5, 1.5])
def test_field_lines_trail_rotation(a, p, n_I):
    r = radii_outside_horizon(a)
    Br, _, Bph, _ = Bfield_gen_power(a, r, TH_EQ, n_I, p, True)
    assert np.all(Bph / Br < 0)


@pytest.mark.parametrize("a", SPINS)
@pytest.mark.parametrize("p", [0, 0.75, 1.0])
def test_isAbove_symmetry(a, p):
    r = radii_outside_horizon(a)
    above = Bfield_gen_power(a, r, TH_EQ, 0.5, p, True)
    below = Bfield_gen_power(a, r, TH_EQ, 0.5, p, False)
    np.testing.assert_allclose(below[0], -above[0])  # B^r flips
    np.testing.assert_allclose(below[1], above[1])   # B^theta continuous
    np.testing.assert_allclose(below[2], -above[2])  # B^phi flips


@pytest.mark.parametrize("a", SPINS)
def test_I0_matches_znajek_condition(a):
    rp = outer_horizon(a)
    omega_H = a / (2 * rp)
    omega_F = omega_H / 2
    # Eq. 21 with psi_0/(2 pi) = 1, M = 1, theta = pi/2: d_theta psi = 1, Sigma_+ = r_+^2
    I0_expected = 2 * np.pi * (omega_F - omega_H) * 1.0 * (2 * rp / rp**2)

    r = np.array([1.5 * rp])
    _, _, Bph, _ = Bfield_gen_power(a, r, TH_EQ, 0, 0, True)
    delta = r**2 - 2 * r + a * a
    I0_from_field = Bph * 2 * np.pi * delta  # n_I = 0, so I(r) = I_0
    np.testing.assert_allclose(I0_from_field, I0_expected, rtol=1e-12)

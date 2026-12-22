"""Checks of the claims in README.md. Run: pytest test_first_site.py (n = 5 is not covered here)"""
from pathlib import Path

import pytest
import scipy.linalg as la

from chain import chain_qfi, evolve, jnp, model, np, op, product_state, site1_qfi
from protocol import full_run

HERE = Path(__file__).parent


def lie_dimension(n, axes):
    drift, _, ctrl, _ = model(n, axes)
    gens, basis, found = [drift, *ctrl], [], []

    def add(A):
        v = np.r_[A.real.ravel(), A.imag.ravel()]
        v = v / np.linalg.norm(v)
        for _ in range(3):
            for b in basis:
                v = v - b * (b @ v)
        if np.linalg.norm(v) > 1e-7:
            v = v / np.linalg.norm(v)
            basis.append(v)
            found.append((v[:4**n] + 1j * v[4**n:]).reshape(2**n, 2**n))

    for g in gens:
        add(g)
    for A in found:  # grows while being iterated
        for g in gens:
            C = 1j * (A @ g - g @ A)
            if np.linalg.norm(C) > 1e-9:
                add(C)
    return len(found)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_controllability(n):
    assert lie_dimension(n, "XY") == n * (2 * n + 1)      # free fermions, so(2n+1)
    assert lie_dimension(n, "XYZ") == 4**n - 1            # universal
    assert lie_dimension(n, "XZ") == 4**n - 1             # universal


def simulate(n, axes, amps, dt, theta, psi):
    """Independent propagation by scipy, one slot at a time."""
    H0 = 0.5 * sum(op(n, {i: a, i + 1: a}) for i in range(n - 1) for a in axes)
    G = sum(op(n, {i: "Z"}) for i in range(n))
    for f, g in amps:
        psi = la.expm(-1j * dt * (H0 + theta * G + f * op(n, {0: "X"}) + g * op(n, {0: "Z"}))) @ psi
    return psi


def test_qfi_against_finite_differences_of_the_density_matrix():
    n, slots, dt, h = 3, 12, 0.4, 1e-5
    amps = np.random.default_rng(3).normal(size=(slots, 2))

    def rho(theta):
        m = simulate(n, "XYZ", amps, dt, theta, product_state(n)).reshape(2, -1)
        return m @ m.conj().T

    r, dr = rho(1.0), (rho(1 + h) - rho(1 - h)) / (2 * h)
    p, v = np.linalg.eigh(r)
    d = v.conj().T @ dr @ v
    expected = sum(2 * abs(d[i, j]) ** 2 / (p[i] + p[j]) for i in range(2) for j in range(2))
    final = evolve(n, "XYZ", jnp.array(amps), jnp.full(slots, dt), jnp.array(product_state(n)),
                   jnp.zeros(2**n, complex))
    assert float(site1_qfi(n, "XYZ", final)) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_xy_bounds_hold_for_random_pulses_and_states(n):
    """Theorem 1 for arbitrary starts, Theorem 2 for the |0...0> start."""
    rng = np.random.default_rng(n)
    slots, dt = 20, 0.3
    T = slots * dt
    for _ in range(10):
        amps = jnp.array(rng.normal(size=(slots, 2)) * 3)
        psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        for start in (product_state(n), psi / np.linalg.norm(psi)):
            final = evolve(n, "XY", amps, jnp.full(slots, dt), jnp.array(start), jnp.zeros(2**n, complex))
            assert site1_qfi(n, "XY", final) <= 16 * T**2 * (1 + 1e-9)
            if start[0] == 1:
                assert chain_qfi(n, final) <= 8 * n * T**2 * (1 + 1e-9)


@pytest.mark.parametrize("n", [3, 4])
def test_heisenberg_chain_beats_the_barrier(n):
    p = np.load(HERE / "pulses" / f"heis_{n}.npz")
    r = full_run(n, "XYZ", p["prep"], p["t_prep"], p["read"], p["t_read"], 300)
    assert 16 < 0.9 * 4 * n**2 < r["site1"] / r["T"] ** 2 <= 4 * n**2

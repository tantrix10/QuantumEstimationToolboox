"""Exact simulation and pulse optimisation of a spin chain with first-site control.

    H(t) = (J/2) sum_i sum_{a in axes} s^a_i s^a_{i+1} + theta sum_i Z_i + f(t) X_1 + g(t) Z_1

Conventions match lin_space/setup.py: J = 1, theta = 1, start state |0...0>, and
maximum conceivable QFI 4 n^2 T^2. axes = 'XY' or 'XYZ' (Heisenberg); 'XZ' also works.
Pulses are arrays of shape (slots, 2) holding (f, g), constant over each slot.
"""
from functools import lru_cache, reduce

import jax
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

PAULI = {
    "I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1]),
}


def op(n, sites):
    """Tensor product of Paulis, e.g. op(3, {0: 'X', 1: 'X'})."""
    return reduce(np.kron, [PAULI[sites.get(i, "I")] for i in range(n)]).astype(complex)


@lru_cache(None)
def model(n, axes, theta=1.0):
    """Return drift, field generator G, controls and first-site observables."""
    G = sum(op(n, {i: "Z"}) for i in range(n))
    H0 = 0.5 * sum((op(n, {i: a, i + 1: a}) for i in range(n - 1) for a in axes),
                   np.zeros((2**n, 2**n), complex))
    return (H0 + theta * G, G, np.stack([op(n, {0: "X"}), op(n, {0: "Z"})]),
            np.stack([op(n, {0: a}) for a in "XYZ"]))


def product_state(n):
    psi = np.zeros(2**n, complex)
    psi[0] = 1
    return psi


def ghz(n):
    psi = np.zeros(2**n, complex)
    psi[[0, -1]] = 2**-0.5
    return psi


def evolve(n, axes, amps, dts, psi, dpsi):
    """Propagate the state together with its exact theta-derivative."""
    drift, G, ctrl, _ = model(n, axes)
    H = drift + jnp.einsum("kj,jab->kab", amps, ctrl)
    d = 2**n
    A = jnp.zeros((amps.shape[0], 2 * d, 2 * d), complex)
    A = A.at[:, :d, :d].set(H).at[:, d:, d:].set(H).at[:, :d, d:].set(G)
    V = jax.vmap(jax.scipy.linalg.expm)(-1j * dts[:, None, None] * A)
    # V = [[U, dU], [0, U]] acts on (dpsi, psi)
    return jax.lax.scan(lambda v, u: (u @ v, None), jnp.concatenate([dpsi, psi]), V)[0]


def propagate(n, axes, amps, dts, states):
    """Propagate the columns of `states`, ignoring any signal gained on the way.

    Cheaper than `evolve`; used to design pulses, never to report a QFI."""
    drift, _, ctrl, _ = model(n, axes)
    H = drift + jnp.einsum("kj,jab->kab", amps, ctrl)
    U = jax.vmap(jax.scipy.linalg.expm)(-1j * dts[:, None, None] * H)
    return jax.lax.scan(lambda v, u: (u @ v, None), states, U)[0]


def bloch(n, axes, final):
    obs = model(n, axes)[3]
    d = 2**n
    dpsi, psi = final[:d], final[d:]
    b = jnp.einsum("a,jab,b->j", psi.conj(), obs, psi).real
    db = 2 * jnp.einsum("a,jab,b->j", dpsi.conj(), obs, psi).real
    return b, db


def site1_qfi(n, axes, final):
    """SLD QFI of the reduced state of site 1, including the mixed-state term."""
    b, db = bloch(n, axes, final)
    return db @ db + (b @ db) ** 2 / (1 - b @ b + 1e-9)


def chain_qfi(n, final):
    """QFI of the whole pure state (all sites measurable)."""
    d = 2**n
    dpsi, psi = final[:d], final[d:]
    return 4 * (jnp.vdot(dpsi, dpsi).real - abs(jnp.vdot(psi, dpsi)) ** 2)


def variance_G(n, axes, final):
    G = jnp.diag(model(n, axes)[1]).real
    p = abs(final[2**n:]) ** 2
    return p @ G**2 - (p @ G) ** 2


def maximise(value, x0, maxiter=500):
    """L-BFGS on -value with exact gradients."""
    vg = jax.jit(jax.value_and_grad(lambda x: -value(x)))

    def fun(x):
        v, g = vg(x)
        return float(v), np.asarray(g, float)

    r = minimize(fun, np.ravel(x0), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, maxfun=2 * maxiter, maxcor=30, ftol=1e-13, gtol=1e-9))
    return r.x, -r.fun

"""Prepare a GHZ state from the end site, hold with controls off, read out at site 1.

    python protocol.py N T_PREP T_READ SLOTS [MAXITER]    -> pulses/heis_N.npz

One pair of pulses is designed per chain and reused for every sensing time.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from chain import (bloch, chain_qfi, evolve, ghz, jnp, maximise, model, np,
                   product_state, propagate, site1_qfi)

PULSES = Path(__file__).parent / "pulses"


def design(n, axes, t_prep, t_read, slots, seed=0, maxiter=400):
    rng = np.random.default_rng(seed)
    G = np.diag(model(n, axes)[1]).real

    def spread(x):
        psi = propagate(n, axes, x.reshape(-1, 2), jnp.full(slots, t_prep / slots),
                        jnp.array(product_state(n)))
        p = abs(psi) ** 2
        return (p @ G**2 - (p @ G) ** 2) / n**2  # equals 1 only for GHZ states

    # Optimise the readout for two GHZ phases, so that it works for every phase.
    zero, one = np.eye(2**n, dtype=complex)[[0, -1]]
    probes = [(zero + ph * one) / 2**0.5 for ph in (1, 1j)]
    states = jnp.array(np.stack([v for p in probes for v in (-1j * G * p, p)], axis=1))

    def readout(x):
        out = propagate(n, axes, x.reshape(-1, 2), jnp.full(slots, t_read / slots), states)
        total = 0
        for i in (0, 2):
            # |db|^2 lower-bounds the QFI, is smooth at pure states, and is maximal
            # for both phases only if the readout is perfect.
            db = bloch(n, axes, jnp.concatenate([out[:, i], out[:, i + 1]]))[1]
            total += db @ db
        return total / (8 * n**2)

    starts = rng.normal(size=(2, 2 * slots))
    with ThreadPoolExecutor(2) as pool:
        (prep, f_prep), (read, f_read) = pool.map(
            lambda job: maximise(*job, maxiter), [(spread, starts[0]), (readout, starts[1])])
    return prep.reshape(-1, 2), read.reshape(-1, 2), f_prep, f_read


def full_run(n, axes, prep, t_prep, read, t_read, hold):
    """Exact QFIs with the field on throughout, including during both pulses."""
    amps = np.concatenate([prep, np.zeros((1, 2)), read])
    dts = np.concatenate([np.full(len(prep), t_prep / len(prep)), [hold],
                          np.full(len(read), t_read / len(read))])
    final = evolve(n, axes, jnp.array(amps), jnp.array(dts), jnp.array(product_state(n)),
                   jnp.zeros(2**n, complex))
    return dict(T=t_prep + hold + t_read, site1=float(site1_qfi(n, axes, final)),
                chain=float(chain_qfi(n, final)), bloch=np.array(bloch(n, axes, final)[0]))


if __name__ == "__main__":
    n, t_prep, t_read, slots = int(sys.argv[1]), *map(float, sys.argv[2:4]), int(sys.argv[4])
    maxiter = int(sys.argv[5]) if len(sys.argv) > 5 else 400
    prep, read, a, b = design(n, "XYZ", t_prep, t_read, slots, maxiter=maxiter)
    PULSES.mkdir(exist_ok=True)
    np.savez(PULSES / f"heis_{n}.npz", prep=prep, read=read, t_prep=t_prep, t_read=t_read)
    print(f"n={n} preparation={a:.7f} readout={b:.7f} max|pulse|={max(abs(prep).max(), abs(read).max()):.1f}")
    for hold in (20, 100, 1000):
        r = full_run(n, "XYZ", prep, t_prep, read, t_read, hold)
        print(f"   T={r['T']:.0f} F1/T^2={r['site1'] / r['T']**2:.2f}  whole chain {r['chain'] / r['T']**2:.2f}  max {4 * n * n}", flush=True)

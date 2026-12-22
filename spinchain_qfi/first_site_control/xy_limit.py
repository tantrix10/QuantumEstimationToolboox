"""Best first-site QFI found for the XY chain by direct optimisation from random pulses.

    python xy_limit.py N T [SEEDS]      prints: N T best F1/T^2 (Theorem 1: never above 16)
"""
import sys

from chain import evolve, jnp, maximise, np, product_state, site1_qfi

n, T, seeds = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3
slots = max(30, int(1.5 * T))
dts = jnp.full(slots, T / slots)


def rate(x):
    return site1_qfi(n, "XY", evolve(n, "XY", x.reshape(-1, 2), dts, jnp.array(product_state(n)),
                                     jnp.zeros(2**n, complex))) / T**2


best = max(maximise(rate, np.random.default_rng(s).normal(size=2 * slots), 300)[1] for s in range(seeds))
print(n, T, round(best, 4))

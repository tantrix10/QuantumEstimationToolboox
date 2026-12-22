"""Heisenberg curves from the saved pulses, XY points from xy_limit.txt -> scaling.png, scaling.txt"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chain import np
from protocol import full_run

HERE = Path(__file__).parent
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
RAMP = {2: "#84b9f3", 3: "#338ced", 4: "#1b64be", 5: "#0e3d7e"}  # ordered in n
ORANGE = "#f47230"
xy = np.loadtxt(HERE / "xy_limit.txt")

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID})
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.5, 1])
rows, longest = [], {}
for n, colour in RAMP.items():
    p = np.load(HERE / "pulses" / f"heis_{n}.npz")
    runs = [full_run(n, "XYZ", p["prep"], p["t_prep"], p["read"], p["t_read"], h)
            for h in np.geomspace(1, 1000, 25)]
    T, F = np.array([r["T"] for r in runs]), np.array([r["site1"] for r in runs])
    a.plot(T, F / T**2, color=colour, lw=2, label=f"Heisenberg chain, n = {n}")
    a.annotate(f"n = {n}", (T[-1], F[-1] / T[-1] ** 2), (6, -3 if n > 2 else -13), textcoords="offset points")
    longest[n] = F[-1] / T[-1] ** 2
    for target in (50, 100, 200, 1000):
        hold = target - p["t_prep"] - p["t_read"]
        r = full_run(n, "XYZ", p["prep"], p["t_prep"], p["read"], p["t_read"], hold)
        rows.append(f"{n} {target:5d} {r['site1'] / target**2:8.2f} {4 * n * n:4d}")
for n, m in ((2, "o"), (3, "s"), (4, "^")):
    q = xy[(xy[:, 0] == n)]
    q = q[np.argsort(q[:, 1])]
    a.plot(q[:, 1], q[:, 2], m, ms=7, mfc=ORANGE, mec="white", mew=1, label=f"XY chain, n = {n} (best found)")
a.axhline(16, color=INK, lw=1, ls="--")
a.text(1050, 18, "XY limit, any n: 16", ha="right", color=MUTED)
a.set(xscale="log", xlim=(2.5, 1900), ylim=(0, 105), xlabel="Total time T, including both pulses",
      ylabel=r"First-site QFI / $T^2$")
a.set_title("Only the Heisenberg chain passes the two-qubit value", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=8.5, loc="upper left")

ns = np.array(list(longest))
grid = np.linspace(1.8, 5.2, 50)
b.plot(grid, 4 * grid**2, color="#1b64be", lw=2)
b.plot(ns, list(longest.values()), "o", ms=9, mfc="#1b64be", mec="white", mew=1.5)
b.axhline(16, color=ORANGE, lw=2)
b.text(3.9, 74, r"Heisenberg: $4n^2$", ha="right")
b.text(5.15, 10, "XY: at most 16", ha="right")
b.set(xticks=[2, 3, 4, 5], ylim=(0, 105), xlabel="Chain length n", ylabel=r"First-site QFI / $T^2$ at T ≈ 1000")
b.set_title("Points: simulated. Lines: theory", loc="left", fontsize=11)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(HERE / "scaling.png", dpi=160)
(HERE / "scaling.txt").write_text("# n  T  F1/T^2  maximum(4n^2)\n" + "\n".join(rows) + "\n")

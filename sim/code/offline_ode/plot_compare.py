import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
runs = [("ge", "ground effect ON", "C0"), ("noge", "ground effect OFF", "C3")]

fig, ax = plt.subplots(1, 4, figsize=(20, 4.4))
for tag, lab, c in runs:
    p = os.path.join(OUT, f"landing_{tag}.npz")
    if not os.path.exists(p):
        continue
    d = np.load(p)
    ax[0].plot(d["t"], d["alt"], c, label=lab)
    ax[1].plot(d["x"], d["alt"], c, label=lab)
    ax[2].plot(d["t"], np.rad2deg(d["phi"]), c, label=lab)
    m = d["t"] > 8.0
    ax[3].plot(d["t"][m], d["vz"][m], c, label=lab)
    s = os.path.join(OUT, f"summary_{tag}.npz")
    if os.path.exists(s):
        print(tag, "impact_vz = %.3f m/s" % float(np.load(s)["impact_vz"]))

titles = ["altitude", "landing path (x-z)", "morphing: tilt phi [deg]", "vertical speed near the ground"]
xlabels = ["t [s]", "x [m]", "t [s]", "t [s]"]
for a, xl, tt in zip(ax, xlabels, titles):
    a.set_xlabel(xl)
    a.set_title(tt)
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
ax[0].set_ylabel("altitude [m]")
ax[3].set_ylabel("vz (down +) [m/s]")
ax[1].axhline(0, color="k", lw=1)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "compare_ge.png"), dpi=140)
print("wrote", os.path.join(OUT, "compare_ge.png"))

import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = os.environ.get("PX4_LOG_CSV", os.path.join(HERE, "out", "px4_flight.csv"))
OUT = os.environ.get("PX4_PLOT_PNG", os.path.join(HERE, "out", "px4_flight_plot.png"))
rows = []
with open(CSV) as f:
    for r in csv.DictReader(f):
        try:
            rows.append(dict(t=float(r["t"]), x=float(r["x"]), y=float(r["y"]),
                             z=float(r["z"]), rel=float(r["rel_alt"]),
                             armed=int(r["armed"]), mode=r["mode"]))
        except Exception:
            pass
t = np.array([r["t"] for r in rows])
x = np.array([r["x"] for r in rows])
y = np.array([r["y"] for r in rows])
rel = np.array([r["rel"] for r in rows])
z = np.array([r["z"] for r in rows])
mode = np.array([r["mode"] for r in rows])
armed = np.array([r["armed"] for r in rows])

fig, ax = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [1.7, 1.0]})
ax[0].plot(t, rel, color="#1668d8", lw=2.4, label="relative altitude (MAVROS)")
ax[0].plot(t, np.maximum(rel, 0), color="#52b788", lw=0.8, alpha=0.8, label="display (clipped at 0)")
ax[0].axhline(0, color="#888", lw=0.8)
ax[0].axhline(1.726, color="#e08a22", lw=1.0, ls="--", label="hover sample 1.726 m")
ax[0].set_xlim(max(0, t.min()), t.max())
ax[0].set_ylim(-0.05, max(2.2, float(np.nanmax(rel)) + 0.25))
ax[0].set_ylabel("relative altitude [m]")
ax[0].set_xlabel("time [s]")
ax[0].set_title("PX4 SITL + Gazebo classic — iris takeoff / hover / land", fontsize=15, weight="bold")
ax[0].grid(alpha=0.25)

# shade modes
colors = {"AUTO.TAKEOFF": "#dce9ff", "AUTO.LOITER": "#e2f5e8", "AUTO.LAND": "#ffe4d6"}
last_t = t[0]; last_m = mode[0]
for i in range(1, len(t)):
    if mode[i] != last_m:
        if last_m in colors:
            ax[0].axvspan(last_t, t[i], color=colors[last_m], alpha=0.75, zorder=0)
        last_t, last_m = t[i], mode[i]
if last_m in colors:
    ax[0].axvspan(last_t, t[-1], color=colors[last_m], alpha=0.75, zorder=0)
# mode labels
for m, lab in [("AUTO.TAKEOFF", "AUTO.TAKEOFF"), ("AUTO.LOITER", "AUTO.LOITER (hover)"), ("AUTO.LAND", "AUTO.LAND")]:
    idx = np.where(mode == m)[0]
    if len(idx) > 0:
        ax[0].text(t[idx[len(idx)//2]], 0.15, lab, ha="center", va="bottom", fontsize=10, color="#333")
ax[0].legend(loc="upper right", fontsize=9)

# bottom: top-down, with altitude color
sc = ax[1].scatter(x, y, c=np.maximum(rel, 0), s=9, cmap="viridis")
ax[1].plot(x, y, color="#888", lw=0.7, alpha=0.6)
ax[1].scatter([x[0]], [y[0]], marker="o", s=50, color="#333", label="start")
ax[1].scatter([x[-1]], [y[-1]], marker="X", s=60, color="#c1121f", label="end")
ax[1].set_aspect("equal", adjustable="box")
ax[1].set_xlabel("local x [m]")
ax[1].set_ylabel("local y [m]")
ax[1].set_title("Top-down path (color = altitude)", fontsize=11)
ax[1].grid(alpha=0.25)
ax[1].legend(loc="upper right", fontsize=9)

fig.text(0.01, 0.012, "source: " + CSV + "  |  PX4-Autopilot + Gazebo 11.10.2 + MAVROS  |  model: iris (SYS_AUTOSTART=10015)", fontsize=8, color="#666")
fig.tight_layout(rect=[0, 0.03, 1, 0.97])
fig.savefig(OUT, dpi=160)
print("wrote", OUT, len(rows), "t", t.min(), t.max(), "rel_max", np.nanmax(rel), "rel_end", rel[-1])

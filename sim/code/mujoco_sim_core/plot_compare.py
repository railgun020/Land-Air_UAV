import os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
runs = [('mujoco_ge', 'GE on', 'C0'), ('mujoco_noge', 'GE off', 'C3')]
fig, ax = plt.subplots(1, 4, figsize=(20, 4.4))
for tag, lab, c in runs:
    p = os.path.join(OUT, tag + '.npz')
    if not os.path.exists(p):
        continue
    d = np.load(p)
    t = d['t']
    ax[0].plot(t, d['alt'], c, label=lab)
    ax[1].plot(d['x'], d['alt'], c, label=lab)
    ax[2].plot(t, np.rad2deg(d['phi']), c, label=lab)
    ax[3].plot(t, d['vz'], c, label=lab)
for a, xl, tt in [(ax[0], 't [s]', 'altitude [m]'), (ax[1], 'x [m]', 'path (x-alt)'),
                  (ax[2], 't [s]', 'tilt phi [deg]'), (ax[3], 't [s]', 'vz (down +) [m/s]')]:
    a.set_xlabel(xl); a.set_title(tt); a.grid(alpha=0.3); a.legend(fontsize=8)
ax[1].axhline(0, color='k', lw=1)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'compare_mujoco.png'), dpi=140)
print('wrote', os.path.join(OUT, 'compare_mujoco.png'))
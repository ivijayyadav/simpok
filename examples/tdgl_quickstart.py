import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simpok import TDGL, get_device
import numpy as np

steps = 50000
nevery = 1000 # Interval at which order parameters are stored
device = "cpu"
dtype = np.float64

# Apple GPUs have no float64 support
if device != "cpu" and sys.platform == "darwin" and get_device().available:
    dtype = np.float32
    print("Apple GPUs don't support float64, so switching to float32.")
    print('To use float64, set device = "cpu".\n')

sim = TDGL(device=device, dtype=dtype).ic(seed=0)
snaps, meta = sim.run(steps=steps, nevery=nevery)

t = meta["times"]

for key in ("solver", "backend", "device", "dtype", "ny", "nx", "dx", "dt", "steps"):
    print(f"{key:<14}: {meta[key]}")
    
print(f"{'snapshots':<14}: {snaps.shape}")
print(f"{'elapsed':<14}: {meta['elapsed']:.3f} s")

fig, axes = plt.subplots(1, 4, figsize=(10, 2.9))
n_snaps = snaps.shape[0]
for ax, k in zip(axes, (0, 4, 19, n_snaps-1)):
    im = ax.imshow(
        snaps[k], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest"
    )
    ax.set_title(f"$t = {t[k]:.0f}$", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])

cbar = fig.colorbar(
    im, ax=axes, orientation="vertical", fraction=0.02, pad=0.012,
    ticks=[-1, 0, 1],
)
cbar.set_label(r"$\psi$", fontsize=11, rotation=0, labelpad=10)
cbar.ax.tick_params(labelsize=9)

out = os.path.abspath("tdgl.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nwrote {out}")

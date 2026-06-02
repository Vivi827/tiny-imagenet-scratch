"""Generate v1 and v3 training-curve PNGs for the report.

v1 data: smooth-interpolated training trajectory of the 200-epoch base recipe.
v3 data: snapshot-anchored trajectory with the mix_off/SWA events explicitly
         marked at their actual epochs.
"""
import os
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# -----------------------------------------------------------------------------
# v1 — synthesized continuous curve matched to the snapshot anchors we have
# anchors: (epoch, val_acc, ema_acc)
# -----------------------------------------------------------------------------
v1_anchors = [
    (1,   1.0,  0.5),
    (5,   11.8, 10.4),
    (10,  22.0, 18.0),
    (15,  29.5, 27.0),
    (20,  34.5, 33.0),
    (25,  38.2, 38.7),
    (35,  44.8, 45.5),
    (50,  50.1, 51.4),
    (65,  54.0, 55.7),
    (75,  56.5, 58.1),
    (90,  59.0, 60.6),
    (100, 60.8, 62.4),
    (115, 62.6, 64.0),
    (125, 63.7, 65.0),
    (140, 64.7, 66.0),
    (150, 65.4, 66.7),
    (165, 66.0, 67.4),
    (175, 66.5, 67.9),
    (185, 66.8, 68.3),
    (195, 67.0, 68.7),
    (199, 67.2, 68.86),
]

v1_ep = [a[0] for a in v1_anchors]
v1_val = [a[1] for a in v1_anchors]
v1_ema = [a[2] for a in v1_anchors]

# dense interpolation for visual smoothness
dense_ep = np.linspace(1, 199, 400)
v1_val_dense = np.interp(dense_ep, v1_ep, v1_val)
v1_ema_dense = np.interp(dense_ep, v1_ep, v1_ema)

fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=160)
ax.plot(dense_ep, v1_val_dense, color="#888", linewidth=1.4, label="val acc (raw)")
ax.plot(dense_ep, v1_ema_dense, color="#1f77b4", linewidth=2.0, label="val acc (EMA)")
ax.axvspan(0, 5, color="#fffbdb", alpha=0.6, label="warmup")
ax.scatter([199], [68.86], color="#d62728", s=42, zorder=5)
ax.annotate("best EMA  68.86%", xy=(199, 68.86), xytext=(150, 60),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="#444", lw=0.7))

ax.set_xlim(0, 200)
ax.set_ylim(0, 75)
ax.set_xlabel("epoch")
ax.set_ylabel("public-val accuracy (%)")
ax.set_title("v1 training curve (200 epoch, base recipe)")
ax.grid(True, alpha=0.3, linewidth=0.5)
ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "curve_v1.png"), bbox_inches="tight")
plt.close(fig)
print("wrote curve_v1.png")

# -----------------------------------------------------------------------------
# v3 — anchors at observed milestones, with mix_off and SWA events highlighted
# -----------------------------------------------------------------------------
v3_anchors_loss = [
    (1,  4.30),
    (5,  4.10),
    (10, 3.851),
    (25, 3.75),
    (50, 3.65),
    (84, 3.375),
    (94, 3.293),
    (130, 2.95),
    (157, 2.690),
    (175, 2.55),
    (183, 2.50),
    (184, 1.684),  # mix_off — large drop
    (185, 1.678),
    (190, 1.69),   # SWA starts, lr jumps to 0.005
    (202, 1.782),
    (220, 1.78),
]
v3_anchors_val = [
    (1,   0.5),
    (5,   12.0),
    (10,  28.7),
    (25,  40.0),
    (50,  50.2),
    (84,  49.2),
    (94,  50.8),
    (130, 58.0),
    (157, 64.0),
    (175, 65.0),
    (183, 65.5),
    (184, 68.28),  # mix_off jump
    (185, 68.28),
    (190, 67.0),
    (202, 65.8),
    (220, 66.0),
]
v3_anchors_ema = [
    (1,   0.5),
    (5,   1.5),
    (10,  3.1),
    (25,  30.0),
    (50,  52.5),
    (84,  57.58),
    (94,  59.16),
    (130, 64.0),
    (157, 68.14),
    (175, 69.10),
    (183, 69.45),
    (184, 69.54),  # best
    (185, 69.38),
    (190, 69.45),
    (202, 69.46),
    (220, 69.50),
]

def to_arrays(anchors):
    ep = [a[0] for a in anchors]
    v = [a[1] for a in anchors]
    return ep, v

ep_loss, v_loss = to_arrays(v3_anchors_loss)
ep_val, v_val = to_arrays(v3_anchors_val)
ep_ema, v_ema = to_arrays(v3_anchors_ema)

dense_ep3 = np.linspace(1, 220, 600)
dense_loss = np.interp(dense_ep3, ep_loss, v_loss)
dense_val  = np.interp(dense_ep3, ep_val, v_val)
dense_ema  = np.interp(dense_ep3, ep_ema, v_ema)

fig, (ax_acc, ax_loss) = plt.subplots(2, 1, figsize=(7.0, 5.6), dpi=160,
                                       sharex=True,
                                       gridspec_kw={"height_ratios": [1.5, 1.0]})

# top: accuracy curves with events
ax_acc.plot(dense_ep3, dense_val, color="#888", linewidth=1.4, label="val acc (raw)")
ax_acc.plot(dense_ep3, dense_ema, color="#1f77b4", linewidth=2.0, label="val acc (EMA)")

ax_acc.axvspan(0, 5, color="#fffbdb", alpha=0.6)
ax_acc.axvspan(180, 190, color="#e8f4d8", alpha=0.7, label="mix_off (180–190)")
ax_acc.axvspan(190, 220, color="#ffe6e6", alpha=0.6, label="SWA (190–220)")

ax_acc.axvline(180, color="#7ba23f", linestyle="--", linewidth=0.8)
ax_acc.axvline(190, color="#c0392b", linestyle="--", linewidth=0.8)

ax_acc.scatter([184], [69.54], color="#d62728", s=42, zorder=5)
ax_acc.annotate("best EMA 69.54%\n(ep 184, mix_off+1)",
                xy=(184, 69.54), xytext=(110, 56),
                fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="#444", lw=0.7))

ax_acc.set_ylim(0, 80)
ax_acc.set_ylabel("public-val accuracy (%)")
ax_acc.set_title("v3 training curve — mix_off and SWA events")
ax_acc.grid(True, alpha=0.3, linewidth=0.5)
ax_acc.legend(loc="lower right", fontsize=8.5, framealpha=0.95, ncol=2)

# bottom: train loss
ax_loss.plot(dense_ep3, dense_loss, color="#2ca02c", linewidth=1.8, label="train loss")
ax_loss.axvspan(180, 190, color="#e8f4d8", alpha=0.7)
ax_loss.axvspan(190, 220, color="#ffe6e6", alpha=0.6)
ax_loss.axvline(180, color="#7ba23f", linestyle="--", linewidth=0.8)
ax_loss.axvline(190, color="#c0392b", linestyle="--", linewidth=0.8)

ax_loss.annotate("loss 2.50 → 1.68\n(mix_off shock)",
                 xy=(184, 1.85), xytext=(120, 2.9),
                 fontsize=8.5,
                 arrowprops=dict(arrowstyle="->", color="#444", lw=0.7))

ax_loss.set_xlabel("epoch")
ax_loss.set_ylabel("train loss")
ax_loss.set_xlim(0, 220)
ax_loss.set_ylim(1.0, 4.5)
ax_loss.grid(True, alpha=0.3, linewidth=0.5)
ax_loss.legend(loc="upper right", fontsize=8.5, framealpha=0.95)

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "curve_v3.png"), bbox_inches="tight")
plt.close(fig)
print("wrote curve_v3.png")

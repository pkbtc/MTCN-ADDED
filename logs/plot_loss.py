import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ── Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv(r"d:\dataset\mtcnet\logs\loss_history.csv")

# ── Style ──────────────────────────────────────────────────────────────────
plt.style.use("dark_background")
ACCENT   = "#7C3AED"      # violet
C_LOSS   = "#F472B6"      # pink
C_ENC    = "#34D399"      # green
C_ALIGN  = "#60A5FA"      # blue
C_LR     = "#FBBF24"      # amber
C_GRAD   = "#F87171"      # red
C_SPEED  = "#A78BFA"      # purple

fig = plt.figure(figsize=(16, 10), facecolor="#0F0F1A")
fig.suptitle("MTCNet — Training Progress", fontsize=18, fontweight="bold",
             color="white", y=0.97)

gs = gridspec.GridSpec(3, 2, figure=fig,
                       hspace=0.55, wspace=0.35,
                       left=0.07, right=0.97, top=0.92, bottom=0.07)

epochs = df["epoch"]

# ── Helper ─────────────────────────────────────────────────────────────────
def styled_ax(ax, title, ylabel):
    ax.set_facecolor("#1A1A2E")
    ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Epoch", color="#888", fontsize=9)
    ax.set_ylabel(ylabel, color="#888", fontsize=9)
    ax.tick_params(colors="#888", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.grid(True, color="#2A2A3E", linewidth=0.6, linestyle="--")
    ax.set_xticks(epochs)

def plot_line(ax, x, y, color, label, marker="o", lw=2):
    ax.plot(x, y, color=color, linewidth=lw, marker=marker,
            markersize=5, label=label, zorder=3)
    ax.fill_between(x, y, alpha=0.12, color=color)
    # annotate last point
    ax.annotate(f"{y.iloc[-1]:.3f}",
                xy=(x.iloc[-1], y.iloc[-1]),
                xytext=(4, 4), textcoords="offset points",
                color=color, fontsize=7.5, fontweight="bold")

# ── 1. Total Loss ──────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
styled_ax(ax1, "Total Loss", "Loss")
plot_line(ax1, epochs, df["loss"], C_LOSS, "loss")
best_ep = df.loc[df["is_best"] == 1, "epoch"]
best_loss = df.loc[df["is_best"] == 1, "loss"]
ax1.scatter(best_ep, best_loss, color="gold", s=60, zorder=5,
            marker="*", label="best")
ax1.legend(fontsize=8, framealpha=0.2)

# ── 2. Encoder & Align Loss ────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
styled_ax(ax2, "Encoder Loss  vs  Align Loss", "Loss")
plot_line(ax2, epochs, df["enc_loss"],   C_ENC,   "enc_loss",   marker="s")
plot_line(ax2, epochs, df["align_loss"], C_ALIGN, "align_loss", marker="^")
ax2.legend(fontsize=8, framealpha=0.2)

# ── 3. Learning Rate ───────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
styled_ax(ax3, "Learning Rate Schedule", "LR")
plot_line(ax3, epochs, df["lr"], C_LR, "lr", marker="D")
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1e}"))

# ── 4. Gradient Norm ───────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
styled_ax(ax4, "Gradient Norm", "grad_norm")
plot_line(ax4, epochs, df["grad_norm"], C_GRAD, "grad_norm", marker="v")

# ── 5. Throughput ─────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 0])
styled_ax(ax5, "Throughput (samples / sec)", "samples/sec")
bars = ax5.bar(epochs, df["samples_per_sec"], color=C_SPEED,
               alpha=0.75, width=0.6, zorder=3)
for bar, val in zip(bars, df["samples_per_sec"]):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f"{val:.2f}", ha="center", va="bottom", color=C_SPEED,
             fontsize=7.5, fontweight="bold")
ax5.set_facecolor("#1A1A2E")

# ── 6. Epoch Time ─────────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 1])
styled_ax(ax6, "Epoch Duration (sec)", "seconds")
plot_line(ax6, epochs, df["epoch_sec"], ACCENT, "epoch_sec", marker="o")

# ── Save & show ───────────────────────────────────────────────────────────
out_path = r"d:\dataset\mtcnet\logs\training_plot.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Saved -> {out_path}")
plt.show()

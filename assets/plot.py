import matplotlib.pyplot as plt
import numpy as np

# Number of diffusion sampling steps
sampling_steps = [1, 10, 25, 40, 50, 80, 100]
x_positions = np.arange(len(sampling_steps))

# MedDiT4SR results
y_meddit4sr = [88.73, 90.37, 90.88, 91.20, 91.22, 91.29, 91.30]

fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

ax.set_facecolor("#F4F7FB")
fig.patch.set_facecolor("white")

ax.plot(
    x_positions,
    y_meddit4sr,
    marker="o",
    color="#8A53E0",
    linewidth=2,
    markersize=6,
    label="MedDiT4SR",
)

# Add the value above each data point
for x, y in zip(x_positions, y_meddit4sr):
    ax.annotate(
        f"{y:.2f}",
        xy=(x, y),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=11,
        color="#333333",
    )

ax.set_title(
    "Effect of the Number of Sampling Steps",
    fontsize=16,
    pad=15,
)
ax.set_xlabel(
    "Number of Sampling Steps",
    fontsize=14,
    labelpad=15,
)
ax.set_ylabel(
    "SSIM on ACDC (%)",
    fontsize=14,
    labelpad=15,
)

ax.set_xticks(x_positions)
ax.set_xticklabels(sampling_steps, fontsize=12)

# Leave additional space for the numerical annotations
ax.set_ylim(88, 92.1)
ax.set_yticks(np.arange(88, 92.5, 1))
ax.tick_params(axis="y", labelsize=12)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#E0E6ED")
ax.spines["bottom"].set_color("#E0E6ED")

ax.grid(
    color="#E5E9F0",
    linestyle="--",
    linewidth=1,
    alpha=0.9,
)
ax.set_axisbelow(True)

ax.legend(
    loc="lower right",
    fontsize=12,
    framealpha=1.0,
    edgecolor="#E0E6ED",
    borderpad=0.8,
    facecolor="white",
)

plt.tight_layout()

plt.savefig(
    "/Birmingham/MedDiT4SR/assets/sampling_steps_performance.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
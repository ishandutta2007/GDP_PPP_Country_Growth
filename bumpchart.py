import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Configuration ---
CSV_PATH = "imf_2027_gdp_ppp_per_capita.csv"
TOP_N = 127                 # Number of top ranks displayed on the y-axis
MAX_CAGR_CAP = None        # Optional: set e.g. 8.0 (%) to cap extreme 20-yr extrapolations
CUSTOM_COUNTRIES = None    # Optional: pass a list like ["United States", "China", "India", ...]
OUTPUT_FILE = "assets/gdp_ppp_bump_chart_2027_2047.png"

# 1. Load data and project 2037 (+10 yr) and 2047 (+20 yr)
df = pd.read_csv(CSV_PATH)

cagr = df["Avg_Growth_3Yr_CAGR_Pct"] / 100.0
if MAX_CAGR_CAP is not None:
    cagr = cagr.clip(upper=MAX_CAGR_CAP / 100.0)

df["IMF_2037"] = df["IMF_2027_Intl_USD"] * ((1 + cagr) ** 10)
df["IMF_2047"] = df["IMF_2027_Intl_USD"] * ((1 + cagr) ** 20)

# Rank across all 188 countries (or within CUSTOM_COUNTRIES if specified)
if CUSTOM_COUNTRIES:
    df = df[df["Country"].isin(CUSTOM_COUNTRIES)].copy()
    TOP_N = len(df)

df["Rank_2027"] = df["IMF_2027_Intl_USD"].rank(ascending=False, method="min").astype(int)
df["Rank_2037"] = df["IMF_2037"].rank(ascending=False, method="min").astype(int)
df["Rank_2047"] = df["IMF_2047"].rank(ascending=False, method="min").astype(int)

# Keep countries appearing in Top N in any of the three years
mask = (df["Rank_2027"] <= TOP_N) | (df["Rank_2037"] <= TOP_N) | (df["Rank_2047"] <= TOP_N)
sub = df[mask].sort_values("Rank_2047").reset_index(drop=True)

# 2. Smooth cosine-eased S-curve helper
def smooth_curve(x_pts, y_pts, steps=60):
    xs, ys = [], []
    for i in range(len(x_pts) - 1):
        t = np.linspace(0, 1, steps)
        ease = 0.5 * (1 - np.cos(np.pi * t))
        xs.extend(x_pts[i] + (x_pts[i + 1] - x_pts[i]) * t)
        ys.extend(y_pts[i] + (y_pts[i + 1] - y_pts[i]) * ease)
    return np.array(xs), np.array(ys)

# High-contrast color palette (avoids washed-out pastels on white background)
PALETTE = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd",
    "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#393b79",
    "#ad494a", "#637939", "#8c6d31", "#7b4173", "#008080",
]

# 3. Plot bump chart
fig, ax = plt.subplots(figsize=(14, max(20, TOP_N * 0.35)), dpi=150)
x_years = [0, 1, 2]
year_labels = ["2027 (Base)", "2037 (+10 yr)", "2047 (+20 yr)"]

for idx, row in sub.iterrows():
    ranks = [row["Rank_2027"], row["Rank_2037"], row["Rank_2047"]]
    in_2047_top = row["Rank_2047"] <= TOP_N

    color = PALETTE[idx % len(PALETTE)] if in_2047_top else "#C0C0C0"
    lw = 2.6 if in_2047_top else 1.2
    alpha = 0.92 if in_2047_top else 0.45
    zorder = 3 if in_2047_top else 1

    xs, ys = smooth_curve(x_years, ranks)
    ax.plot(xs, ys, color=color, linewidth=lw, alpha=alpha, zorder=zorder)
    ax.scatter(
        x_years, ranks, color=color,
        s=60 if in_2047_top else 28,
        edgecolors="white", linewidth=1.2, zorder=zorder + 1
    )

    # Left label (2027)
    if row["Rank_2027"] <= TOP_N:
        ax.text(
            -0.04, row["Rank_2027"], f"#{row['Rank_2027']}  {row['Country']}",
            ha="right", va="center", fontsize=12,
            fontweight="bold" if in_2047_top else "normal",
            color=color if in_2047_top else "#666666"
        )

    # Right label (2047) with rank delta and CAGR
    if in_2047_top:
        delta = row["Rank_2027"] - row["Rank_2047"]
        arrow = f"▲{delta}" if delta > 0 else (f"▼{abs(delta)}" if delta < 0 else "—")
        ax.text(
            2.04, row["Rank_2047"],
            f"#{row['Rank_2047']}  {row['Country']} ({arrow}, {row['Avg_Growth_3Yr_CAGR_Pct']:.1f}%)",
            ha="left", va="center", fontsize=12, fontweight="bold", color=color
        )

# 4. Formatting
ax.set_xlim(-0.55, 2.85)
ax.set_ylim(TOP_N + 0.8, 0.3)  # Inverted: Rank #1 at top; clips entrants smoothly from bottom
ax.set_xticks(x_years)
ax.set_xticklabels(year_labels, fontsize=8, fontweight="bold")
# ax.set_yticks(range(1, TOP_N + 1))
ax.set_yticks([])
ax.set_ylabel("Global Rank (GDP PPP per Capita)", fontsize=10, fontweight="bold", labelpad=70)

cap_note = f" | CAGR capped at {MAX_CAGR_CAP}%" if MAX_CAGR_CAP else ""
ax.set_title(
    f"Projected GDP (PPP) per Capita Rank Shifts: 2027 → 2037 → 2047 (Top {TOP_N}{cap_note})",
    fontsize=13, fontweight="bold", pad=16
)

ax.grid(axis="x", linestyle="--", alpha=0.35)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.tick_params(axis="both", length=0)

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=200, bbox_inches="tight")
plt.show()

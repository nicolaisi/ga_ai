"""
Weight sensitivity analysis for the three-objective fitness function.

Tests how the identity and score of the best sensor configuration
changes across a grid of weight combinations (alpha, beta, gamma)
for (detection_rate, coverage_score, speed_score).

Notation matches the paper:
  alpha (α) = detection rate weight
  beta  (β) = coverage score weight
  gamma (γ) = speed score weight

All weights sum to 1.0. No CFD re-runs needed — uses the 800 already-
evaluated configurations stored in output/ai/data/training_data.pkl.
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from itertools import product

# ── Load evaluated configurations ────────────────────────────────────────────
df = pickle.load(open('output/ai/data/training_data.pkl', 'rb'))
det = df['detection_rate'].values
spd = df['speed_score'].values
cov = df['coverage_score'].values

BASELINE = (0.35, 0.30, 0.35)   # (alpha, beta, gamma) used in the paper

# ── Weight grid ───────────────────────────────────────────────────────────────
step  = 0.05
vals  = np.arange(0.10, 0.61, step)
triples = [(a, b, g)
           for a, b, g in product(np.round(vals, 2), repeat=3)
           if abs(a + b + g - 1.0) < 1e-6]

print(f"Evaluating {len(triples)} weight combinations …")

# ── Compute best config and its score for every weight triple ─────────────────
records = []
baseline_idx = int(np.argmax(BASELINE[0]*det + BASELINE[1]*cov + BASELINE[2]*spd))

for a, b, g in triples:
    scores = a*det + b*cov + g*spd
    best_i = int(np.argmax(scores))
    records.append({
        'alpha': a, 'beta': b, 'gamma': g,
        'best_idx':   best_i,
        'best_score': float(scores[best_i]),
        'same_config': best_i == baseline_idx,
    })

res = pd.DataFrame(records)
same_frac = res['same_config'].mean()
print(f"Baseline best config ({baseline_idx}) is still optimal in "
      f"{same_frac*100:.1f}% of weight combinations.")
print(f"Best-config score range: "
      f"{res['best_score'].min():.4f} – {res['best_score'].max():.4f}")

# ── Figure 1: heatmaps of best-config fitness for three beta slices ───────────
beta_slices = [0.20, 0.30, 0.40]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, b_val in zip(axes, beta_slices):
    sub = res[np.isclose(res['beta'], b_val)]
    if sub.empty:
        ax.set_visible(False)
        continue
    pivot = sub.pivot(index='gamma', columns='alpha', values='best_score')
    im = ax.imshow(pivot.values, aspect='auto', origin='lower',
                   cmap='YlOrRd',
                   vmin=res['best_score'].min(),
                   vmax=res['best_score'].max())
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f'{v:.2f}' for v in pivot.columns], fontsize=7, rotation=45)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f'{v:.2f}' for v in pivot.index], fontsize=7)
    ax.set_xlabel('α  (detection rate weight)', fontsize=9)
    ax.set_ylabel('γ  (speed score weight)',    fontsize=9)
    ax.set_title(f'β = {b_val:.2f}  (coverage weight)', fontsize=10, fontweight='bold')
    # Mark baseline
    base_sub = sub[np.isclose(sub['alpha'], BASELINE[0]) & np.isclose(sub['gamma'], BASELINE[2])]
    if not base_sub.empty:
        col_idx = list(pivot.columns).index(BASELINE[0])
        row_idx = list(pivot.index).index(BASELINE[2])
        ax.plot(col_idx, row_idx, 'b*', markersize=12, label='Baseline')
    plt.colorbar(im, ax=ax, shrink=0.85, label='Best composite fitness')

axes[0].legend(fontsize=8, loc='upper left')
plt.suptitle('Sensitivity of Best Fitness to Weight Choice\n'
             '(α + β + γ = 1,  each slice fixes β)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('output/ai/fig/weight_sensitivity_fitness.png', dpi=200)
plt.close()
print("  → output/ai/fig/weight_sensitivity_fitness.png")

# ── Figure 2: heatmaps of whether the same config wins ───────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
cmap_bin = mcolors.ListedColormap(['#f28e2b', '#4e79a7'])   # orange=different, blue=same

for ax, b_val in zip(axes, beta_slices):
    sub = res[np.isclose(res['beta'], b_val)]
    if sub.empty:
        ax.set_visible(False)
        continue
    pivot = sub.pivot(index='gamma', columns='alpha', values='same_config').astype(float)
    ax.imshow(pivot.values, aspect='auto', origin='lower',
              cmap=cmap_bin, vmin=0, vmax=1)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f'{v:.2f}' for v in pivot.columns], fontsize=7, rotation=45)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f'{v:.2f}' for v in pivot.index], fontsize=7)
    ax.set_xlabel('α  (detection rate weight)', fontsize=9)
    ax.set_ylabel('γ  (speed score weight)',    fontsize=9)
    ax.set_title(f'β = {b_val:.2f}  (coverage weight)', fontsize=10, fontweight='bold')
    # Mark baseline
    base_sub = sub[np.isclose(sub['alpha'], BASELINE[0]) & np.isclose(sub['gamma'], BASELINE[2])]
    if not base_sub.empty:
        col_idx = list(pivot.columns).index(BASELINE[0])
        row_idx = list(pivot.index).index(BASELINE[2])
        ax.plot(col_idx, row_idx, 'r*', markersize=12)

from matplotlib.patches import Patch
from matplotlib.lines import Line2D
legend_els = [Patch(facecolor='#4e79a7', label='Same optimal config'),
              Patch(facecolor='#f28e2b', label='Different optimal config'),
              Line2D([0], [0], marker='*', color='w', markerfacecolor='red',
                     markersize=12, label='Baseline (α=0.35, β=0.30, γ=0.35)')]
fig.legend(handles=legend_els, loc='lower center', ncol=3,
           fontsize=9, bbox_to_anchor=(0.5, -0.04))
plt.suptitle('Stability of Optimal Configuration Across Weight Choices\n'
             '(α + β + γ = 1,  each slice fixes β)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('output/ai/fig/weight_sensitivity_stability.png', dpi=200,
            bbox_inches='tight')
plt.close()
print("  → output/ai/fig/weight_sensitivity_stability.png")

# ── Figure 3: score distribution of the top configs across all weights ────────
top_configs = res['best_idx'].value_counts().head(10)
baseline_score_spread = []
for a, b, g in triples:
    s = a*det[baseline_idx] + b*cov[baseline_idx] + g*spd[baseline_idx]
    baseline_score_spread.append(s)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].bar(range(len(top_configs)), top_configs.values, color='steelblue', edgecolor='white')
axes[0].set_xticks(range(len(top_configs)))
axes[0].set_xticklabels([f'Config {i}' + (' ★' if i == baseline_idx else '')
                          for i in top_configs.index], rotation=30, ha='right', fontsize=8)
axes[0].set_ylabel('Weight combinations won')
axes[0].set_title(f'Most Frequently Optimal Configurations (n={len(top_configs)})', fontweight='bold')

axes[1].hist(baseline_score_spread, bins=30, color='mediumseagreen', edgecolor='white')
axes[1].axvline(np.mean(baseline_score_spread), color='red', ls='--',
                label=f'Mean = {np.mean(baseline_score_spread):.4f}')
axes[1].set_xlabel('Composite fitness of baseline config')
axes[1].set_ylabel('Count of weight combinations')
axes[1].set_title('Baseline Config Score Across All Weight Combinations', fontweight='bold')
axes[1].legend(fontsize=9)

plt.suptitle('Robustness of the Baseline Optimal Configuration', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('output/ai/fig/weight_sensitivity_robustness.png', dpi=200)
plt.close()
print("  → output/ai/fig/weight_sensitivity_robustness.png")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n── Summary ──────────────────────────────────────────────────────")
print(f"  Total weight combinations tested : {len(triples)}")
print(f"  Baseline weights (α, β, γ)       : {BASELINE}")
print(f"  Baseline optimal config index    : {baseline_idx}")
print(f"  Configs that ever win            : {res['best_idx'].nunique()}")
print(f"  Baseline config wins in          : {same_frac*100:.1f}% of combinations")
print(f"  Baseline score range             : "
      f"{min(baseline_score_spread):.4f} – {max(baseline_score_spread):.4f}")

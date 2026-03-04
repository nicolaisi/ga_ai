import json, numpy as np, matplotlib.pyplot as plt

GA  = json.load(open("output/comparison/comparison_metrics_GA.json"))
AI  = json.load(open("output/comparison/comparison_metrics_AI_DeepSets.json"))

# ── Figure 1: Convergence curves (key paper figure) ──────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ga_t = GA["convergence_trace"]
ai_t = AI["convergence_trace"]
ax.plot([p["n_true_evals"] for p in ga_t],
        [p["best_fitness"]  for p in ga_t],
        label="GA", color="tomato", lw=2)
ax.plot([p["n_true_evals"] for p in ai_t],
        [p["best_fitness"]  for p in ai_t],
        label="AI (DeepSets)", color="steelblue", lw=2, ls="--")
ax.set_xlabel("True CFD Evaluations"); ax.set_ylabel("Best Fitness")
ax.set_title("Convergence: GA vs AI DeepSets")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("output/comparison/convergence.png", dpi=300)
plt.close(); print("Saved convergence.png")

# ── Figure 2: Metrics bar chart (Table + Figure in paper) ────────────────────
metrics = ["detection_rate", "speed_score", "coverage_score", "best_fitness"]
labels  = ["Detection Rate", "Speed Score", "Coverage Score", "Composite"]
ga_vals = [GA["optimization_quality"][m] for m in metrics]
ai_vals = [AI["optimization_quality"][m] for m in metrics]
x = np.arange(len(metrics)); w = 0.35
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - w/2, ga_vals, w, label="GA",           color="tomato",      ec="black", lw=0.7)
ax.bar(x + w/2, ai_vals, w, label="AI (DeepSets)", color="steelblue",   ec="black", lw=0.7)
for xi, (g, a) in enumerate(zip(ga_vals, ai_vals)):
    ax.text(xi - w/2, g + 0.01, f"{g:.3f}", ha="center", fontsize=9)
    ax.text(xi + w/2, a + 0.01, f"{a:.3f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylim(0, 1.15); ax.set_ylabel("Score")
ax.set_title("True CFD Evaluation: GA vs AI DeepSets")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig("output/comparison/metrics_bar.png", dpi=300)
plt.close(); print("Saved metrics_bar.png")

# ── Figure 3: Detection rate by leak rate ────────────────────────────────────
ga_lr = GA["detection_by_leak_rate"]
ai_lr = AI["detection_by_leak_rate"]
rates = sorted(ga_lr.keys(), key=int)
ga_r  = [ga_lr[r]["rate"] for r in rates]
ai_r  = [ai_lr[r]["rate"] for r in rates]
x = np.arange(len(rates)); w = 0.35
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x - w/2, ga_r, w, label="GA",           color="tomato",    ec="black", lw=0.7)
ax.bar(x + w/2, ai_r, w, label="AI (DeepSets)", color="steelblue", ec="black", lw=0.7)
ax.set_xticks(x); ax.set_xticklabels([f"{r} g/s" for r in rates])
ax.set_ylim(0, 1.15); ax.set_ylabel("Detection Rate"); ax.set_xlabel("Leak Rate")
ax.set_title("Detection Rate by Leak Rate: GA vs AI")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig("output/comparison/detection_by_leak_rate.png", dpi=300)
plt.close(); print("Saved detection_by_leak_rate.png")

# ── Print Table 1 (paste directly into paper) ────────────────────────────────
print("\n── Table 1: Method Comparison ─────────────────────────────────────────")
print(f"{'Metric':<30} {'GA':>10} {'AI':>12}  {'Delta':>8}")
print("-" * 65)
for m, lab in zip(metrics, labels):
    g = GA["optimization_quality"][m]
    a = AI["optimization_quality"][m]
    sym = "▲" if a - g > 1e-4 else ("▼" if a - g < -1e-4 else "≈")
    print(f"{lab:<30} {g:>10.4f} {a:>12.4f}  {sym}{abs(a-g):>7.4f}")
print("-" * 65)
print(f"\n{'True CFD Evaluations':<30} "
      f"{GA['true_cfd_evals']['total']:>10,} "
      f"{AI['true_cfd_evals']['total']:>12,}")
print(f"{'Total Runtime (min)':<30} "
      f"{GA['runtime_s']['total']/60:>10.1f} "
      f"{AI['runtime_s']['total']/60:>12.1f}")
t_ga = GA["detection_timing"]; t_ai = AI["detection_timing"]
print(f"{'Mean Detection Time (s)':<30} "
      f"{t_ga.get('mean_s','N/A'):>10} "
      f"{t_ai.get('mean_s','N/A'):>12}")
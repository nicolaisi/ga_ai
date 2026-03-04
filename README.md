# Sensor Placement Optimisation for H₂ Safety
### GA vs AI DeepSets — Underground Parking Garage

> **Institute for Data Processing and Electronics (IPE) · Karlsruhe Institute of Technology**

This repository contains two sensor placement optimisation pipelines for hydrogen leak detection in underground parking facilities. The Genetic Algorithm (GA) performs direct physics-driven search over 11,000+ CFD evaluations. The AI DeepSets surrogate learns from the GA's search history and achieves equivalent composite fitness in 14× fewer evaluations.

---

## Results at a Glance

| Metric | GA | AI (DeepSets) | Δ |
|:---|:---:|:---:|:---:|
| Composite Fitness | 0.8271 | 0.8258 | ▼ 0.0013 |
| Detection Rate | 0.9611 | 0.9167 | ▼ 0.044 |
| Speed Score | 0.8271 | 0.6469 | ▼ 0.180 |
| Coverage Score | 0.5285 | 0.9287 | ▲ 0.400 |
| Blind Spot Area | 4.0% | 6.53% | ▼ 2.5 pp |
| True CFD Evaluations | 11,307 | 801 | **▼ 93% fewer** |
| Runtime | 142.9 min | 18.9 min | **▼ 87% faster** |

---

## Project Structure

```
sensor_optimization_GA/
├── cfd_data/                          ← CFD NetCDF scenario files (required)
├── sensor_optimization_GA.py          ← GA optimisation pipeline
├── sensor_optimization_AI.py          ← AI DeepSets surrogate pipeline
├── comparison_logger.py               ← Shared metrics module (required by both)
├── plot_comparison.py                 ← Generate paper comparison figures
├── results.py                         ← Print final results table
├── requirements.txt                   ← Python dependencies
├── output/
│   ├── data/                          ← GA results, population history
│   ├── fig/                           ← GA figures
│   ├── ai/
│   │   ├── data/                      ← AI results, trained model
│   │   ├── fig/                       ← AI figures, parity plots
│   │   └── models/                    ← Saved DeepSets surrogate
│   └── comparison/                    ← Standardised JSON metrics (both methods)
└── README.md
```

---

## Setup

### 1 — Prerequisites

Make sure you have Python 3.9 or later installed:

```bash
python3 --version
```

### 2 — Create a virtual environment

```bash
# Create the environment (only needs to be done once)
python3 -m venv env

# Activate it
source env/bin/activate          # Linux / macOS
# env\Scripts\activate           # Windows
```

Your terminal prompt should now show `(env)` at the start of the line.

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs NumPy, SciPy, pandas, matplotlib, netCDF4, DEAP, and all other required packages. The install takes 1–3 minutes depending on your connection.

---

## Running the Pipeline

> **Important:** Steps must be run in order. The AI script reads the GA's output file (`output/data/optimization_results_full.pkl`). If that file does not exist, the AI script will fail.

---

### Step 1 — Run the Genetic Algorithm

```bash
python sensor_optimization_GA.py
```

**What it does:** Runs 100 generations of NSGA-II over a population of 150 sensor configurations, evaluating each against all CFD scenarios. Every configuration is assessed on detection rate, speed score, and coverage score using true physics.

**Runtime:** 2–3 hours on a standard workstation (GPU not required).

**Key outputs:**

```
output/data/optimization_results_full.pkl   ← population history (required by AI script)
output/data/optimal_sensor_config.json      ← best GA sensor configuration
output/comparison/comparison_metrics_GA.json
output/fig/                                 ← convergence curves, sensor layout figures
```

You will see live progress like this:

```
Generation   0 | Best fitness: 0.6812 | Det: 0.821 | Spd: 0.634 | Cov: 0.523
Generation  10 | Best fitness: 0.7441 | Det: 0.881 | Spd: 0.712 | Cov: 0.601
...
Generation 100 | Best fitness: 0.8271 | Det: 0.961 | Spd: 0.827 | Cov: 0.529
```

---

### Step 2 — Run the AI DeepSets Surrogate

```bash
python sensor_optimization_AI.py
```

**What it does:** Loads the GA's population history, labels 1,200 configurations with true CFD scores (speed-biased sampling), trains a DeepSets neural network surrogate, then runs 20 trust-region gradient restarts to find the optimal sensor configuration.

**Runtime:** 15–25 minutes.

**Key outputs:**

```
output/ai/data/ai_optimal_sensor_config.json
output/ai/models/deepsets.pkl               ← trained surrogate model
output/ai/fig/parity_plots.png              ← surrogate accuracy (check R² > 0.88)
output/ai/fig/training_curves.png
output/comparison/comparison_metrics_AI_DeepSets.json
```

You will see surrogate training progress followed by 20 gradient restarts:

```
Epoch  30/500  train=0.01823  val=0.01654  R²=0.7341
Epoch  60/500  train=0.00941  val=0.00887  R²=0.8812
...
  R 1/20  fit=0.84  pen=0.001✓  dist=2.3m  iters=87
  R 2/20  fit=0.83  pen=0.000✓  dist=1.8m  iters=64
```

**Tip:** If `Surrogate R²` is below 0.85 at the end, rerun with a larger training set:

```bash
# Edit the last lines of sensor_optimization_AI.py:
main(
    n_eval      = 1500,   # increase from 1200
    epochs      = 500,
    n_restarts  = 20,
    trust_radius= 5.0,
)
```

---

### Step 3 — Generate comparison figures

```bash
python plot_comparison.py
```

**Runtime:** Under 1 minute.

**Outputs:**

```
output/comparison/convergence.png             ← GA vs AI convergence (main paper figure)
output/comparison/metrics_bar.png             ← side-by-side fitness component bars
output/comparison/detection_by_leak_rate.png  ← detection rate at each leak rate
```

And prints Table 1 directly to the terminal:

```
── Table 1: Method Comparison ─────────────────────────────────────────
Metric                                 GA           AI     Delta
-----------------------------------------------------------------
Detection Rate                     0.9611       0.9167  ▼ 0.0444
Speed Score                        0.8271       0.6469  ▼ 0.1802
Coverage Score                     0.5285       0.9287  ▲ 0.4002
Composite                          0.8271       0.8258  ▼ 0.0013
-----------------------------------------------------------------
True CFD Evaluations               11,307          801
Total Runtime (min)                 142.9         18.9
Mean Detection Time (s)              8.53         8.82
```

---

### Step 4 — Print full results

```bash
python results.py
```

**Runtime:** A few seconds (reads from saved JSON files, no recomputation).

**Output:** Detailed per-method breakdown including blind spot area, detection by leak rate, and coverage statistics:

```
── GA ──────────────────────────
  Composite Fitness : 0.8271
  Detection Rate    : 0.9611
  ...
  Detection by leak rate:
        1 g/s : 80.6%
       30 g/s : 100.0%
── AI ──────────────────────────
  Composite Fitness : 0.8258
  Detection Rate    : 0.9167
  ...
  Detection by leak rate:
        1 g/s : 58.3%
       30 g/s : 100.0%
```

---

## Common Issues

**`ModuleNotFoundError: No module named 'comparison_logger'`**
Make sure `comparison_logger.py` is in the same directory as both optimisation scripts. It is not installed as a package — it must sit alongside the other files.

**`FileNotFoundError: output/data/optimization_results_full.pkl`**
The GA script has not been run yet, or it failed before saving. Run Step 1 first and check that it completes without errors.

**`Surrogate R² = 0.83` warning**
The surrogate did not learn accurately enough. This usually means the training data is too small or unbalanced. Increase `n_eval` to 1500 and `epochs` to 600 in the `main()` call at the bottom of `sensor_optimization_AI.py`.

**`NameError: name 'CFDDataGenerator' is not defined`**
The AI script imports from the GA script. Both files must be in the same directory. Do not rename `sensor_optimization_GA.py`.

**`Surrogate gap > 0.05` (surrogate predicts much higher than true CFD)**
Tighten the trust radius in the `main()` call:
```python
trust_radius = 3.0   # down from 5.0
```

**Out of memory during training**
Reduce `batch_size` from 32 to 16 in the `main()` call.

---

## Deactivating the environment

When you are done:

```bash
deactivate
```

To reactivate later:

```bash
source env/bin/activate
```

---

## Citation

If you use this code, please cite:

```
[Paper citation to be added upon publication]
Institute for Data Processing and Electronics (IPE)
Karlsruhe Institute of Technology
```

---

## Contact

**Nicholas Tan Jerome**
Postdoctoral Researcher & Group Lead, AI for Experiments
Institute for Data Processing and Electronics (IPE) · KIT

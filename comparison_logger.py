#!/usr/bin/env python3
"""
comparison_logger.py — Shared module for GA and AI sensor optimization scripts.
Produces: output/comparison/comparison_metrics_<METHOD>.json
Schema is identical for both methods, enabling direct side-by-side analysis.
"""
import json
import numpy as np
from datetime import datetime
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
from collections import defaultdict

OUT_DIR = Path("output/comparison")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_per_leak_rate_detection(sensor_config, scenarios, thr):
    counts = defaultdict(lambda: {"detected": 0, "total": 0})
    for sc in scenarios:
        rate = sc["leak_rate"]
        C    = sc["concentration_timeseries"]
        pts  = np.array(sensor_config, dtype=np.float64)
        detected = False
        for t in range(C.shape[3]):
            itp = RegularGridInterpolator(
                (sc["grid"]["x"], sc["grid"]["y"], sc["grid"]["z"]),
                C[:, :, :, t], method="linear",
                bounds_error=False, fill_value=0.0)
            if float(itp(pts).max()) > thr:
                detected = True
                break
        counts[rate]["total"]    += 1
        counts[rate]["detected"] += int(detected)
    return {
        str(int(k)): {
            "detected": v["detected"],
            "total":    v["total"],
            "rate":     round(v["detected"] / max(v["total"], 1), 4),
        }
        for k, v in sorted(counts.items())
    }


def compute_coverage_stats(sensor_config, length, width, det_r, nx=100, ny=60):
    xs = np.linspace(0, length, nx)
    ys = np.linspace(0, width,  ny)
    X, Y = np.meshgrid(xs, ys)
    cov  = np.zeros_like(X, dtype=int)
    for sx, sy, _ in sensor_config:
        cov += (np.sqrt((X - sx) ** 2 + (Y - sy) ** 2) <= det_r).astype(int)
    total = cov.size
    return {
        "blind_spot_pct":       round(float(np.sum(cov == 0) / total * 100), 2),
        "coverage_1sensor_pct": round(float(np.sum(cov >= 1) / total * 100), 2),
        "coverage_2sensor_pct": round(float(np.sum(cov >= 2) / total * 100), 2),
    }


def compute_detection_timing(sensor_config, scenarios, thr, timestep_s=1.0):
    det_times = []
    max_t = scenarios[0]["concentration_timeseries"].shape[3]
    for sc in scenarios:
        C   = sc["concentration_timeseries"]
        pts = np.array(sensor_config, dtype=np.float64)
        found = None
        for t in range(max_t):
            itp = RegularGridInterpolator(
                (sc["grid"]["x"], sc["grid"]["y"], sc["grid"]["z"]),
                C[:, :, :, t], method="linear",
                bounds_error=False, fill_value=0.0)
            if float(itp(pts).max()) > thr:
                found = t * timestep_s
                break
        det_times.append(found)
    detected = [t for t in det_times if t is not None]
    n = len(scenarios)
    if not detected:
        return {"mean_s": None, "median_s": None, "best_s": None,
                "worst_s": None, "std_s": None,
                "detection_rate": 0.0, "detected": 0, "total": n}
    return {
        "mean_s":         round(float(np.mean(detected)),   2),
        "median_s":       round(float(np.median(detected)), 2),
        "best_s":         round(float(np.min(detected)),    2),
        "worst_s":        round(float(np.max(detected)),    2),
        "std_s":          round(float(np.std(detected)),    2),
        "detection_rate": round(len(detected) / n,          4),
        "detected":       len(detected),
        "total":          n,
    }


def save_comparison_metrics(
    method,
    sensor_config,
    scenarios,
    facility,
    detection_radius,
    fitness_components,
    convergence_trace,
    runtime_s,
    true_cfd_evals,
    timestep_s=1.0,
):
    """
    Compute all comparison metrics and write standardised JSON.

    Parameters
    ----------
    method             : str   — "GA" or "AI_DeepSets"
    sensor_config      : list  — [(x,y,z), ...] best configuration
    scenarios          : list  — CFD scenario dicts
    facility           : ParkingGarageFacility instance
    detection_radius   : float — geometric detection radius in metres
    fitness_components : dict  — must have: fitness, detection_rate,
                                  speed_score, coverage_score
    convergence_trace  : list  — [{"n_true_evals": int, "best_fitness": float}, ...]
    runtime_s          : dict  — total / data_loading / optimization / validation
    true_cfd_evals     : dict  — total / training / optimization / validation
    timestep_s         : float — seconds per CFD timestep (default 1.0)
    """
    print(f"\n{'='*70}")
    print(f"  SAVING COMPARISON METRICS  [{method}]")
    print(f"{'='*70}")

    thr      = facility.detection_threshold
    per_leak = compute_per_leak_rate_detection(sensor_config, scenarios, thr)
    cov      = compute_coverage_stats(sensor_config, facility.length,
                                      facility.width, detection_radius)
    timing   = compute_detection_timing(sensor_config, scenarios, thr, timestep_s)

    metrics = {
        "method":        method,
        "run_timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "runtime_s": {
            k: round(runtime_s.get(k, 0), 1)
            for k in ("total", "data_loading", "optimization", "validation")
        },
        "true_cfd_evals": {
            k: int(true_cfd_evals.get(k, 0))
            for k in ("total", "training", "optimization", "validation")
        },
        "optimization_quality": {
            "best_fitness":         round(float(fitness_components["fitness"]),        4),
            "detection_rate":       round(float(fitness_components["detection_rate"]), 4),
            "speed_score":          round(float(fitness_components["speed_score"]),    4),
            "coverage_score":       round(float(fitness_components["coverage_score"]), 4),
            "blind_spot_pct":       cov["blind_spot_pct"],
            "coverage_1sensor_pct": cov["coverage_1sensor_pct"],
            "coverage_2sensor_pct": cov["coverage_2sensor_pct"],
        },
        "detection_by_leak_rate": per_leak,
        "detection_timing":       timing,
        "convergence_trace":      convergence_trace,
        "sensor_configuration": [
            {"sensor_id": i + 1,
             "x": round(float(x), 4),
             "y": round(float(y), 4),
             "z": round(float(z), 4)}
            for i, (x, y, z) in enumerate(sensor_config)
        ],
    }

    out_path = OUT_DIR / f"comparison_metrics_{method}.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    q = metrics["optimization_quality"]
    print(f"\n  Best Fitness        : {q['best_fitness']:.4f}")
    print(f"  Detection Rate      : {q['detection_rate']:.1%}")
    print(f"  Speed Score         : {q['speed_score']:.4f}")
    print(f"  Coverage Score      : {q['coverage_score']:.4f}")
    print(f"  Blind Spots         : {q['blind_spot_pct']}%")
    print(f"  >=2-sensor coverage : {q['coverage_2sensor_pct']}%")
    print(f"  True CFD Evals      : {metrics['true_cfd_evals']['total']:,}")
    print(f"  Total Runtime       : {metrics['runtime_s']['total'] / 60:.1f} min")
    print(f"\n  Detection by leak rate:")
    for lr, v in per_leak.items():
        print(f"    {lr:>5} g/s : {v['detected']}/{v['total']} ({v['rate']:.1%})")
    if timing.get("mean_s") is not None:
        print(f"\n  Detection timing : "
              f"mean={timing['mean_s']}s  median={timing['median_s']}s  "
              f"best={timing['best_s']}s  worst={timing['worst_s']}s")
    print(f"\n  Saved -> {out_path}")
    print(f"{'='*70}\n")
    return metrics

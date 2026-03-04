import json

GA = json.load(open("output/comparison/comparison_metrics_GA.json"))
AI = json.load(open("output/comparison/comparison_metrics_AI_DeepSets.json"))

# Quick printout of everything you need
for method, data in [("GA", GA), ("AI", AI)]:
    q = data["optimization_quality"]
    t = data["detection_timing"]
    e = data["true_cfd_evals"]
    r = data["runtime_s"]
    print(f"\n── {method} ──────────────────────────")
    print(f"  Composite Fitness : {q['best_fitness']}")
    print(f"  Detection Rate    : {q['detection_rate']}")
    print(f"  Speed Score       : {q['speed_score']}")
    print(f"  Coverage Score    : {q['coverage_score']}")
    print(f"  Blind Spot        : {q['blind_spot_pct']}%")
    print(f"  >=2 Sensor Cov    : {q['coverage_2sensor_pct']}%")
    print(f"  Mean Det. Time    : {t.get('mean_s')} s")
    print(f"  True CFD Evals    : {e['total']:,}")
    print(f"  Runtime           : {r['total']/60:.1f} min")
    print(f"  Detection by leak rate:")
    for rate, v in data["detection_by_leak_rate"].items():
        print(f"    {rate:>5} g/s : {v['rate']:.1%}")
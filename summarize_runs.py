"""Summarize five independent evaluations; never substitute a single run for replicates."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev


SEEDS = (38, 238, 987, 761, 561)
T975_DF4 = 2.7764451051977987
PROTOCOL_KEYS = ("dataset", "split", "manifest_sha256", "imgsz", "max_det",
                 "ap_confidence_floor", "operating_confidence", "nms_iou", "mask_policy")


def summarize(records, seeds=SEEDS):
    if len(seeds) != 5 or len(set(seeds)) != 5 or len(records) != 5:
        raise ValueError("Exactly five distinct seeds and five evaluation records are required.")
    actual_seeds = [r["checkpoint"]["seed"] for r in records]
    if set(actual_seeds) != set(seeds) or len(set(actual_seeds)) != 5:
        raise ValueError("The evaluation seeds must match the five requested seeds exactly.")
    first = records[0]
    for key in PROTOCOL_KEYS:
        if key not in first or any(r.get(key) != first[key] for r in records[1:]):
            raise ValueError(f"Missing or inconsistent evaluation protocol field: {key}")
    for key in ("kind", "scale", "auxiliary_target"):
        if any(r["checkpoint"].get(key) != first["checkpoint"].get(key) for r in records[1:]):
            raise ValueError(f"Inconsistent model field: {key}")
    if len({r["checkpoint_sha256"] for r in records}) != 5:
        raise ValueError("Repeated checkpoint contents do not constitute independent runs.")
    for key in ("images", "hole_boxes", "valid_masks", "target_labelled_images"):
        if any(r["support"].get(key) != first["support"].get(key) for r in records[1:]):
            raise ValueError(f"Inconsistent evaluation support: {key}")
    if any(set(r["metrics"]) != set(first["metrics"]) for r in records[1:]):
        raise ValueError("The metric sets differ between runs.")
    metrics, unavailable = {}, []
    for key in first["metrics"]:
        if key == "fitness":
            continue
        values = [r["metrics"][key] for r in records]
        if all(v is None for v in values):
            unavailable.append(key)
            continue
        if any(v is None or not math.isfinite(v) for v in values):
            raise ValueError(f"Incomplete/nonfinite metric across five runs: {key}")
        average, sd = mean(values), stdev(values)
        half = T975_DF4*sd/math.sqrt(5)
        metrics[key] = {"mean": average, "sample_sd": sd, "ci95": [average-half, average+half],
                        "values_by_seed": {str(r['checkpoint']['seed']): r['metrics'][key] for r in records}}
    return {"n": 5, "seeds": list(seeds), "ci_method": "Student t interval for the mean; df=4",
            "metric_units": "Same as evaluation inputs; AP/recall/IoU are fractions, not percentages.",
            "protocol": {key: first[key] for key in PROTOCOL_KEYS}, "metrics": metrics,
            "unavailable_metrics": unavailable, "checkpoint_sha256": [r["checkpoint_sha256"] for r in records]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs=5)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs=5, default=SEEDS)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = summarize([json.loads(path.read_text(encoding="utf-8-sig")) for path in args.inputs], args.seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

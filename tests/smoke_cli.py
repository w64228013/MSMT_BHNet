"""Two tiny training stages and external fitting on artificial images, CPU only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from tests.test_core import write_fixture


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = args.output.resolve()
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    repo = Path(__file__).resolve().parents[1]
    data = write_fixture(root/"synthetic_internal")
    external = write_fixture(root/"synthetic_external")
    for path in external.parent.glob("*.jsonl"):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            row["objects"] = [obj for obj in row["objects"] if obj["semantic_class"] != "target"]
        path.write_text("\n".join(json.dumps(row) for row in rows)+"\n", encoding="utf-8")
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONUTF8": "1"}
    results = []

    def call(name, *command):
        logfile = root/f"{name}.log"
        with logfile.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, *map(str, command)], cwd=repo, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{name} failed; inspect {logfile}")
        results.append(name)
        print(f"PASS {name}", flush=True)

    train_options = ["--seeds", 38, "--device", "cpu", "--scale", "n", "--imgsz", 64,
                     "--batch", 2, "--workers", 0, "--no-amp", "--base-epochs", 1, "--converge-epochs", 1]
    for kind in ("baseline", "msmt"):
        runroot = root/f"runs_{kind}"
        call(f"{kind}_train", "train.py", "--data", data, "--kind", kind, "--from-scratch",
             "--stage", "both", "--output", runroot, *train_options)
        fitted = runroot/f"{kind}_seed_38"/"converge"/"weights"/"best.pt"
        call(f"{kind}_evaluate", "evaluate.py", "--weights", fitted, "--data", data, "--device", "cpu",
             "--imgsz", 64, "--output", root/f"{kind}_test.json")
        record = json.loads((root/f"{kind}_test.json").read_text(encoding="utf-8"))
        assert record["checkpoint"]["seed"] == 38
        assert record["checkpoint"]["auxiliary_target"]
        assert record["metrics"]["auxiliary/target_iou"] is not None
        call(f"{kind}_predict", "predict.py", "--weights", fitted, "--source", data.parent/"test_0.png",
             "--device", "cpu", "--imgsz", 64, "--save-target", "--save-masks",
             "--output", root/f"predictions_{kind}")
        prediction = json.loads((root/f"predictions_{kind}"/"predictions.jsonl").read_text(encoding="utf-8").strip())
        assert prediction["target_probability_png_16bit"]
        target = torch.load(fitted, map_location="cpu", weights_only=False)["ema"].model[-1].target_head.state_dict()
        external_runs = root/f"runs_external_{kind}"
        call(f"{kind}_external", "train.py", "--data", external, "--kind", kind, "--init", fitted,
             "--freeze-target", "--stage", "base", "--output", external_runs, *train_options)
        external_fit = external_runs/f"{kind}_seed_38"/"base"/"weights"/"best.pt"
        saved = torch.load(external_fit, map_location="cpu", weights_only=False)["ema"]
        for key, value in saved.model[-1].target_head.state_dict().items():
            torch.testing.assert_close(value, target[key], rtol=0, atol=0)
        call(f"{kind}_external_evaluate", "evaluate.py", "--weights", external_fit, "--data", external,
             "--device", "cpu", "--imgsz", 64, "--output", root/f"{kind}_external_test.json")
        external_record = json.loads((root/f"{kind}_external_test.json").read_text(encoding="utf-8"))
        assert external_record["metrics"]["auxiliary/target_iou"] is None
        assert external_record["support"]["target_labelled_images"] == 0
    (root/"smoke_summary.json").write_text(json.dumps(
        {"purpose": "software validation on artificial images; not experiment results", "passed": results},
        indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

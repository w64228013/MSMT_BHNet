"""Partition and replicate checks use artificial records, not paper measurements."""
from copy import deepcopy
import json
from pathlib import Path
from statistics import stdev
import unittest

from msmt.partitions import apply_partition_map, validate_counts
from summarize_runs import PROTOCOL_KEYS, SEEDS, summarize
from train import build_overrides
from types import SimpleNamespace


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.grouped = {"test": [{"source_key": k, "image": f"{k}_{i}.png"}
                                 for k in ("a", "b", "c") for i in (1, 2)]}

    def test_fixed_map_preserves_all_source_group_members(self):
        mapped = apply_partition_map(self.grouped, {"train": ["c"], "val": ["a"], "test": ["b"]})
        self.assertEqual([r["image"] for r in mapped["train"]], ["c_1.png", "c_2.png"])
        self.assertTrue(all(r["split"] == "train" for r in mapped["train"]))
        validate_counts(mapped, {s: {"images": 2, "source_groups": 1} for s in mapped})
        with self.assertRaises(ValueError):
            validate_counts(mapped, {"test": {"images": 3, "source_groups": 1}})

    def test_overlapping_incomplete_and_unknown_group_maps_are_rejected(self):
        for mapping in ({"train": ["a"], "val": ["b"], "test": ["a", "c"]},
                        {"train": ["a"], "val": ["b"], "test": []},
                        {"train": ["a"], "val": ["b"], "test": ["unknown"]}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                apply_partition_map(self.grouped, mapping)

    def records(self):
        return [{**{key: "synthetic" for key in PROTOCOL_KEYS},
                 "checkpoint": {"seed": seed, "kind": "synthetic", "scale": "n", "auxiliary_target": True},
                 "checkpoint_sha256": f"artificial_hash_{seed}",
                 "support": {"images": 1, "hole_boxes": 2, "valid_masks": 1, "target_labelled_images": 0},
                 "metrics": {"example": i+1, "unavailable": None}}
                for i, seed in enumerate(SEEDS)]

    def test_five_run_interval_uses_sample_sd_and_four_degrees_of_freedom(self):
        result = summarize(self.records())
        metric = result["metrics"]["example"]
        self.assertEqual(metric["mean"], 3.)
        self.assertEqual(metric["sample_sd"], stdev([1, 2, 3, 4, 5]))
        self.assertAlmostEqual(metric["ci95"][0], 1.03675684, places=7)
        self.assertEqual(result["unavailable_metrics"], ["unavailable"])

    def test_duplicate_runs_changed_protocol_or_partial_metrics_are_rejected(self):
        originals = self.records()
        for field in ("seed", "hash", "manifest", "metric"):
            records = deepcopy(originals)
            if field == "seed":
                records[1]["checkpoint"]["seed"] = SEEDS[0]
            elif field == "hash":
                records[1]["checkpoint_sha256"] = records[0]["checkpoint_sha256"]
            elif field == "manifest":
                records[1]["manifest_sha256"] = "different_test_partition"
            else:
                records[1]["metrics"]["example"] = None
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(records)

    def test_same_two_stage_budget_and_distinct_augmentations_for_both_models(self):
        config = json.loads((Path(__file__).resolve().parents[1]/"configs"/"training.json").read_text())
        for kind in ("baseline", "msmt"):
            args = SimpleNamespace(kind=kind, batch=None, base_epochs=None, converge_epochs=None, scale=None,
                                   data=Path("synthetic.json"), imgsz=None, workers=0, device="cpu",
                                   no_amp=True, freeze_target=True)
            base = build_overrides(config, args, 38, "base", Path("base"))
            convergence = build_overrides(config, args, 38, "converge", Path("converge"))
            self.assertEqual(base["epochs"]+convergence["epochs"], 350)
            self.assertEqual(convergence["lr0"], base["lr0"]*.1)
            self.assertEqual((base["degrees"], convergence["degrees"]), (5., 3.))
            self.assertEqual((base["translate"], convergence["translate"]), (.05, .02))
            self.assertIn("target_head", base["freeze"][0])


if __name__ == "__main__":
    unittest.main()

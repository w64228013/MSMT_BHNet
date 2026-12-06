"""Ultralytics optimizer/checkpoint loop with a complete MSMT model and mixed-label data."""
from copy import copy
from pathlib import Path

import torch
from ultralytics.data.build import build_dataloader
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER

from .data import ManifestDataset, load_data_config, read_manifest
from .model import BaselineModel, MSMTModel
from .validator import MixedValidator


class MSMTTrainer(SegmentationTrainer):
    def __init__(self, overrides, method_settings=None, kind="msmt", scale="s", _callbacks=None):
        self.method_settings = method_settings or {}
        self.kind, self.scale = kind, scale
        super().__init__(overrides=overrides, _callbacks=_callbacks)
        if self.world_size > 1:
            raise ValueError("This implementation supports one GPU per run; the five seeds run sequentially.")

    def get_dataset(self):
        data = load_data_config(self.args.data, training=True)
        rows = read_manifest(data["train"])
        has_targets = any(o['semantic_class'] == 'target' and o.get('polygon_xy_norm')
                          for row in rows for o in row['objects'])
        if not has_targets:
            if not self.method_settings.get("freeze_target") or not self.method_settings.get("detach_target"):
                raise ValueError("Without Target labels, use a matching internally trained checkpoint and --freeze-target.")
            if not str(self.args.model).endswith(".pt"):
                raise ValueError("A trained checkpoint with an auxiliary Target branch is required.")
        return data

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.kind == "msmt":
            model = MSMTModel(self.scale, self.method_settings, verbose=False)
        else:
            model = BaselineModel(self.scale, self.method_settings, verbose=False)
        if weights is not None:
            if self.method_settings.get("freeze_target") and (
                not isinstance(weights, type(model)) or not hasattr(weights.model[-1], "target_head")
            ):
                raise ValueError("Frozen Target fitting requires a matching checkpoint with a learned Target branch.")
            source = weights.float().state_dict()
            target = model.state_dict()
            shared = {k: v for k, v in source.items() if k in target and v.shape == target[k].shape}
            if not isinstance(weights, type(model)) and self.kind == "msmt":
                # Transfer only the YOLO11 backbone from a native pretrained checkpoint.
                shared = {k: v for k, v in shared.items() if k.startswith("model.") and int(k.split('.')[1]) < 11}
                backbone_keys = {k for k in target if k.startswith("model.") and int(k.split('.')[1]) < 11}
                if set(shared) != backbone_keys:
                    raise ValueError("Initialization must have a matching YOLO11 backbone and model scale.")
            if not shared:
                raise ValueError("No matching model tensors in initialization checkpoint.")
            if isinstance(weights, type(model)) and len(shared) != len(target):
                raise ValueError("Checkpoint architecture/scale differs from the requested model.")
            model.load_state_dict(shared, strict=False)
            LOGGER.info(f"Loaded {len(shared)}/{len(target)} tensors into {self.kind}.")
        elif self.method_settings.get("freeze_target"):
            raise ValueError("Cannot freeze an uninitialized Target branch; supply a fitted --init checkpoint.")
        return model

    def build_dataset(self, img_path, mode="train", batch=None):
        return ManifestDataset(img_path, self.data["path"], self.args.imgsz, mode == "train", self.args,
                               mask_ratio=4 if mode == "train" else 1)

    def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        return build_dataloader(dataset, batch=batch_size if mode == "train" else min(batch_size, 4),
                                workers=self.args.workers, shuffle=mode == "train", rank=-1,
                                drop_last=False, pin_memory=self.device.type == "cuda")

    def get_validator(self):
        self.loss_names = ("det_loss", "mask_loss", "target_loss", "total_loss")
        return MixedValidator(self.test_loader, self.save_dir, copy(self.args), self.callbacks, self.data,
                              self.method_settings.get("operating_confidence", .25))

    def final_eval(self):
        # Keep optimizer states in last.pt so interrupted runs remain resumable.
        # Final evaluation stays on val; test requires the separate evaluate.py command.
        if self.best.exists():
            self.validator.args.plots = False
            self.metrics = self.validator(model=str(self.best))
            self.metrics.pop("fitness", None)
            self.run_callbacks("on_fit_epoch_end")

    def plot_training_labels(self):
        pass  # Auxiliary Target is not an instance class; do not use native class plots.

    def plot_training_samples(self, batch, ni):
        pass

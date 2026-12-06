"""Prepare the two existing archives, preserving boxes, valid polygons and target availability."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import re
import zipfile

from PIL import Image

from msmt.partitions import EXTERNAL_COUNTS, apply_partition_map, validate_counts

ARCHIVES = {"projectile": "ProjectileImpactEvaluationSegm.v2i.yolov7pytorch.zip",
            "external": "Bullet holes external.v3i.yolov7pytorch.zip"}


def polygon_area(points):
    return abs(sum(points[i][0]*points[(i+1)%len(points)][1] - points[(i+1)%len(points)][0]*points[i][1]
                   for i in range(len(points))))/2


def parse_label(text, dataset):
    objects = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        values = [float(v) for v in line.split()]
        class_id, coords = int(values[0]), values[1:]
        if dataset == "projectile":
            semantic = "bullet_hole" if 0 <= class_id <= 10 else {11: "target", 12: "black_contour"}.get(class_id)
        else:
            semantic = "bullet_hole" if class_id == 0 else None
        if semantic is None:
            raise ValueError(f"Unexpected class {class_id} on label line {lineno}")
        polygon = None
        if len(coords) == 4:
            x, y, w, h = coords
            bbox = [max(0, x-w/2), max(0, y-h/2), min(1, x+w/2), min(1, y+h/2)]
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            points = [[max(0, min(1, coords[i])), max(0, min(1, coords[i+1]))] for i in range(0, len(coords), 2)]
            bbox = [min(p[0] for p in points), min(p[1] for p in points),
                    max(p[0] for p in points), max(p[1] for p in points)]
            if len({tuple(p) for p in points}) >= 3 and polygon_area(points) > 1e-12:
                polygon = points
        else:
            raise ValueError(f"Malformed coordinates on label line {lineno}")
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError(f"Zero-area annotation on label line {lineno}")
        objects.append({"original_class_id": class_id, "semantic_class": semantic,
                        "bbox_xyxy_norm": bbox, "polygon_xy_norm": polygon,
                        "detection_valid": semantic == "bullet_hole",
                        "mask_valid": semantic == "bullet_hole" and polygon is not None})
    return objects


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def prepare(archive_root, output, external_fit=False, split_seed=38,
            external_partition_map=None, require_paper_external_counts=False):
    if external_fit and external_partition_map:
        raise ValueError("Choose a supplied partition map or a new random split, not both.")
    if require_paper_external_counts and not external_partition_map:
        raise ValueError("Paper partition checks require the actual --external-partition-map.")
    allocation = None
    if external_partition_map:
        allocation = json.loads(Path(external_partition_map).read_text(encoding="utf-8-sig"))
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}; choose a new output directory.")
    output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for dataset, archive_name in ARCHIVES.items():
        grouped = defaultdict(list)
        with zipfile.ZipFile(Path(archive_root)/archive_name) as archive:
            names = set(archive.namelist())
            for member in sorted(names):
                if "/images/" not in member or Path(member).suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                split = member.split("/images/")[0].split("/")[-1]
                split = "val" if split in ("valid", "val") else split
                if split not in ("train", "val", "test"):
                    raise ValueError(f"Unknown export split: {member}")
                label = str(Path(member.replace("/images/", "/labels/")).with_suffix(".txt")).replace("\\", "/")
                if label not in names:
                    raise ValueError(f"Missing annotation file: {label}")
                data = archive.read(member)
                with Image.open(io.BytesIO(data)) as image:
                    width, height = image.size
                destination = output/"images"/dataset/split/Path(member).name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
                key = re.sub(r"\.rf\.[a-fA-F0-9]+$", "", Path(member).stem)
                key = re.sub(r"_(jpg|jpeg|png)$", "", key, flags=re.IGNORECASE)
                record = {"dataset": dataset, "split": split, "source_key": key,
                          "image": destination.relative_to(output).as_posix(), "width": width, "height": height,
                          "sha256": hashlib.sha256(data).hexdigest(),
                          "objects": parse_label(archive.read(label).decode("utf-8-sig"), dataset)}
                grouped[split].append(record)
        if dataset == "external" and external_partition_map:
            grouped = apply_partition_map(grouped, allocation)
            if require_paper_external_counts:
                validate_counts(grouped, EXTERNAL_COUNTS)
        elif dataset == "external" and external_fit:
            by_group = defaultdict(list)
            for records in grouped.values():
                for record in records:
                    by_group[record["source_key"]].append(record)
            keys = sorted(by_group)
            random.Random(split_seed).shuffle(keys)
            ntrain, nval = int(.70*len(keys)), int(.10*len(keys))
            allocations = {"train": keys[:ntrain], "val": keys[ntrain:ntrain+nval], "test": keys[ntrain+nval:]}
            grouped = {}
            for split, keys in allocations.items():
                grouped[split] = [{**r, "split": split} for k in keys for r in by_group[k]]
        config = {"path": ".", "dataset": dataset, "names": {"0": "bullet_hole"},
                  "train": None, "val": None, "test": None}
        if dataset == "external" and require_paper_external_counts:
            config["expected_counts"] = EXTERNAL_COUNTS
        dataset_report = {}
        for split, rows in grouped.items():
            filename = f"{dataset}_{split}.jsonl"
            with (output/filename).open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False)+"\n")
            config[split] = filename
            objects = [o for r in rows for o in r["objects"] if o["semantic_class"] == "bullet_hole"]
            dataset_report[split] = {"images": len(rows), "source_groups": len({r['source_key'] for r in rows}),
                                     "hole_boxes": len(objects), "valid_hole_masks": sum(o["mask_valid"] for o in objects),
                                     "target_labelled_images": sum(any(o['semantic_class']=='target' and o['polygon_xy_norm']
                                                                       for o in r['objects']) for r in rows)}
        write_json(output/f"{dataset}.json", config)
        reports[dataset] = dataset_report
    write_json(output/"preparation_summary.json", {"new_random_external_split": external_fit,
               "split_seed": split_seed if external_fit else None,
               "external_partition_source": str(Path(external_partition_map).resolve()) if external_partition_map else "archive",
               "external_partition_map_sha256": hashlib.sha256(Path(external_partition_map).read_bytes()).hexdigest()
                   if external_partition_map else None,
               "paper_external_counts_checked": require_paper_external_counts, "datasets": reports})
    print(json.dumps(reports, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, default=Path(__file__).resolve().parent.parent/"数据集")
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent/"data")
    p.add_argument("--external-fit", action="store_true", help="Explicitly create a new 70/10/20 source-group split.")
    p.add_argument("--external-partition-map", type=Path,
                   help="JSON containing the actual train/val/test lists of source_key values.")
    p.add_argument("--require-paper-external-counts", action="store_true",
                   help="Check a supplied map against 464/74/143 images and 187/28/54 source groups.")
    p.add_argument("--split-seed", type=int, default=38)
    args = p.parse_args()
    prepare(args.archives, args.output, args.external_fit, args.split_seed,
            args.external_partition_map, args.require_paper_external_counts)


if __name__ == "__main__":
    main()

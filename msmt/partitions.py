"""Import explicit source-group assignments without inventing an experimental split."""
from collections import defaultdict


EXTERNAL_COUNTS = {
    "train": {"images": 464, "source_groups": 187},
    "val": {"images": 74, "source_groups": 28},
    "test": {"images": 143, "source_groups": 54},
}


def partition_counts(grouped):
    return {split: {"images": len(rows), "source_groups": len({r["source_key"] for r in rows})}
            for split, rows in grouped.items()}


def validate_counts(grouped, expected):
    actual = partition_counts(grouped)
    for split, counts in expected.items():
        if split not in actual:
            raise ValueError(f"Missing required partition: {split}")
        for key, value in counts.items():
            if actual[split][key] != value:
                raise ValueError(f"{split} {key}: expected {value}, found {actual[split][key]}.")
    return actual


def apply_partition_map(grouped, allocations):
    """Every available source group must occur exactly once in train/val/test."""
    if set(allocations) != {"train", "val", "test"}:
        raise ValueError("A partition map must contain exactly train, val and test lists.")
    by_group = defaultdict(list)
    for rows in grouped.values():
        for row in rows:
            by_group[row["source_key"]].append(row)
    seen = set()
    for split, keys in allocations.items():
        if not isinstance(keys, list) or not keys or not all(isinstance(k, str) for k in keys):
            raise ValueError(f"{split} must be a nonempty list of source_key strings.")
        if len(set(keys)) != len(keys) or seen.intersection(keys):
            raise ValueError("Repeated source groups in the partition map.")
        seen.update(keys)
    if seen != set(by_group):
        missing, unknown = set(by_group)-seen, seen-set(by_group)
        raise ValueError(f"Partition map mismatch: {len(missing)} unassigned and {len(unknown)} unknown groups.")
    return {split: [{**row, "split": split} for key in keys for row in by_group[key]]
            for split, keys in allocations.items()}

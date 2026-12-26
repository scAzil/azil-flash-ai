"""Generate a private expert profile from local MCT1 files with llama.cpp's replay tool."""
import argparse
import runpy
from collections import Counter
from pathlib import Path


def choose(sequences):
    counts = Counter()
    for sequence in sequences:
        unique = set(sequence)
        if any(type(k) is not int or not 0 <= k < 43 * 256 for k in unique):
            raise ValueError("Invalid expert index")
        counts.update(unique)
    if len(counts) < 1024:
        raise ValueError("Supply traces covering at least 1024 distinct GPU misses")
    return sorted(counts, key=lambda k: (-counts[k], k))[:1024]


def misses(api, path):
    layers, used, groups, records = api["read_trace"](path)
    if layers != 43 or used != 6 or len(groups) != 1:
        raise ValueError("Unsupported trace layout")
    group = groups[0]
    if (group.layers != list(range(43)) or group.n_expert != 256 or
            list(group.nb2) != [2752512] * 3):
        raise ValueError("Unexpected expert geometry")
    slots = api["n_slots_of"](group, 6278, 0, used)
    if slots != 796:
        raise ValueError("Unexpected slot count")
    cache = api["ClassLRU"](group.layers, 256, slots)
    for layer, n, ids in records:
        if layer not in group.layers or n != used or any(not 0 <= e < 256 for e in ids):
            raise ValueError("Invalid routing record")
        for expert in sorted(set(ids)):
            if cache.slot_map[layer][expert] >= slots:
                yield layer * 256 + expert
        cache.plan(layer, ids, n, 0, lambda _: 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llama", type=Path, help="Trusted llama.cpp source checkout")
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    api = runpy.run_path(str(args.llama / "scripts" / "moe-cache-tune.py"))
    profile = choose(misses(api, path) for path in args.traces)
    with args.output.open("x", encoding="ascii") as f:
        f.writelines(f"{key}\n" for key in profile)


if __name__ == "__main__":
    main()

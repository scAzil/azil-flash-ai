"""Verify local AZiL v0.7 A/B logs; print only timing and traffic aggregates."""
import argparse
from pathlib import Path
import re
import runpy


def require(valid, msg):
    if not valid:
        raise ValueError(msg)


def check(api, folder, order):
    logs = (folder / "engine.log").read_text("utf8", errors="replace").split("START_ARM ")
    stdout = (folder / "events.txt").read_text("utf8").splitlines()
    require(len(logs) == 5 and logs[0].count("loaded meta data with") == 1, "Incomplete engine log")
    require(sum(line.startswith("MODEL ") for line in stdout) == 1, "Expected one model load")
    starts = [i for i, line in enumerate(stdout) if line.startswith("ARM ")] + [len(stdout)]
    require(len(starts) == 5, "Expected four arms")
    reference = None
    rows = []
    count = 96 if order == "7557" else 48
    for index, mode in enumerate(order):
        key = str(index + 1) + "b" + mode
        lines = stdout[starts[index]:starts[index+1]]
        log = logs[index+1]
        require(lines[0] == "ARM " + key and log.startswith(key), "Run order mismatch")
        require("failed" not in log.lower() and "direct I/O on" in log and
                "AZ06 policy=5 " in log and "AZiL v0.3: lazy" in log, "Reader unavailable")
        require(("AZ07 demand only" in log) == (mode == "7"), "Cache mode mismatch")

        def one(tag):
            matches = [line.split() for line in lines if line.startswith(tag + " ")]
            require(len(matches) == 1, "Missing or repeated " + tag)
            return matches[0]

        def number(pattern):
            match = re.search(pattern, log)
            require(match is not None, "Missing engine counter")
            return float(match[1])

        samples = [one("TOKENS " + name)[2:] for name in ("story", "math")]
        require(all(len(ids) == count+1 for ids in samples), "Wrong decode length")
        trace = api["read_trace"](folder / (key+".trace"))
        layers, used, (group,), records = trace
        require((layers, used, group.n_expert) == (43, 6, 256), "Trace layout mismatch")
        n = 2*count + sum(int(one("FIRST " + label)[2]) for label in ("story", "math"))
        require(api["trace_tokens"](trace) == n, "Incomplete trace")
        if reference is None:
            reference = samples, records
        require(reference == (samples, records), "Token or routing mismatch")
        direct = number(r"direct I/O: ([\d.]+) MiB read")
        served = number(r"RAM served ([\d.]+) MiB")
        misses = number(r"misses = (\d+)")
        require(abs(direct+served-misses*7.875) < .021, "Byte accounting mismatch")
        if mode == "7":
            stats = re.search(r"AZ07 calls=(\d+) admitted=(\d+) reused=(\d+) replaced=(\d+) bypass=(\d+) resident=(\d+)",log)
            require(stats is not None, "No dynamic counters")
            calls, admitted, reused, replaced, bypass, resident = map(int, stats.groups())
            require(admitted-replaced == resident <= 2592 and reused <= admitted and
                    calls == misses*3 and abs(direct-(admitted+bypass)*2.625)<.011, "Dynamic counter mismatch")
        elapsed = sum(float(one("DONE " + label)[-1]) for label in ("story", "math"))
        one("FREED")
        rows.append((key, direct, elapsed, float(one("WALL")[-1])))
    for mode in "57":
        selected = [r for r in rows if r[0].endswith(mode)]
        speed = 4*count/sum(r[2] for r in selected)
        print(mode, "mean direct MiB", sum(r[1] for r in selected)/2,
              "decode tokens/s", round(speed, 4), "mean seconds", sum(r[3] for r in selected)/2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("llama", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("order", choices=["5775", "7557"])
    args = p.parse_args()
    check(runpy.run_path(str(args.llama / "scripts/moe-cache-tune.py")), args.folder,args.order)

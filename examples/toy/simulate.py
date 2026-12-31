"""Make up data/measurements.csv, the table of the toy example. In a real project a lab would give you this file.

It has 100 samples in ten batches. `slow_measure_kJ` is the truth, and `cheap_score` is the truth plus noise.
`coin_flip` is a random number that has nothing to do with either, as a control.

For its intervals claimcheck draws whole batches, because the samples of a real batch are not independent. So the
number of batches counts, and not the number of samples. With only a few batches, noise can look like a finding.

`snakemake -c4` runs this with seed 7. Or run `python simulate.py` in this folder.
"""

import argparse
import csv
import random
from pathlib import Path

N_BATCHES = 10
PER_BATCH = 10
PROXY_NOISE = 1.2  # standard deviation added to the truth, arbitrary units


def main() -> int:
    """Draw the samples batch by batch and write the table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/measurements.csv")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    rows = []
    for b in range(N_BATCHES):
        for i in range(PER_BATCH):
            truth = rng.uniform(0, 10)
            cheap = round(truth + rng.gauss(0, PROXY_NOISE), 3)
            rows.append(
                {
                    "sample": f"b{b}s{i}",
                    "batch": f"batch{b}",
                    "cheap_score": cheap,
                    "slow_measure_kJ": round(truth, 3),
                    "coin_flip": round(rng.uniform(0, 1), 3),
                    # The claim R3 looks only at the sign of this. It is worked out and not drawn, because one more
                    # random number here would change every value after it.
                    "proxy_error": round(cheap - round(truth, 3), 3),
                }
            )

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{out}: {len(rows)} rows, {N_BATCHES} batches, seed {a.seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

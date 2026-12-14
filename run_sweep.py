"""Generate the original and refined wing maps with step and window controls."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import argparse
import csv
from time import perf_counter

import numpy as np
from wing_solver import march, peak, static_twist

DATA = Path(__file__).resolve().parent / "data"
RATIOS = [i/20 for i in range(6, 21)]
DURATIONS = [0.25 + 3*i/16 for i in range(21)]
COLUMNS = ["r", "duration", "N", "dt", "end", "peak", "t_peak", "lag", "D"]
# (mesh intervals, inverse time step, final time)
RUNS = {"draft": (64, 256, 10), "base": (1024, 1024, 20),
        "half_dt": (1024, 2048, 10), "fine": (2048, 2048, 20),
        "fine_half": (2048, 4096, 10)}


def run_case(args):
    n, inv_dt, end, r, duration = args
    sol = march(n, r, 0.1, 1/inv_dt, end, duration)
    rows = []
    for window in sorted({10, end}):
        p, t = peak(sol.tip[:window * inv_dt+1], sol.dt)
        rows.append((r, duration, n, sol.dt, window, p, t, t-duration, p/static_twist(r)))
    return rows


def save(name, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA/(name+".csv")).open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(COLUMNS)
        out.writerows(rows)


def maps(pool, names):
    for name in names:
        start = perf_counter()
        params = RUNS[name]
        args = [(*params, r, p) for r, p in product(RATIOS, DURATIONS)]
        all_rows = list(pool.map(run_case, args))
        rows = [v[0] for v in all_rows]
        save(name, rows)
        if params[2] == 20:
            save("long_window" if name == "base" else "fine_long", [v[1] for v in all_rows])
        print(name, "cases before unloading", sum(v[7] < 0 for v in rows),
              "elapsed (s)", round(perf_counter()-start, 1), flush=True)


def corners(pool):
    args = [(n, max(n, 256), 10, r, p) for r,p in product([0.3,1.0],[0.25,4.0])
            for n in (64, 128, 256, 512, 1024, 2048, 4096)]
    args += [(4096, 4096, 10, 0.35, 0.25)]  # largest observed spatial change
    save("corners", [a[0] for a in pool.map(run_case, args)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cases", nargs="+", choices=[*RUNS,"corners"],
                        default=[*RUNS,"corners"])
    options = parser.parse_args()
    with ProcessPoolExecutor(max_workers=options.workers) as executor:
        maps(executor, [x for x in options.cases if x in RUNS])
        if "corners" in options.cases:
            corners(executor)

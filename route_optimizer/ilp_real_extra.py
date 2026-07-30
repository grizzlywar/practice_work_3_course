"""Догоняем ILP на реальных данных: демо-партия и серии.

Нужно, чтобы точный метод был в таблицах не только для малых партий.
На больших партиях решатель почти наверняка упрётся в лимит времени —
это тоже результат: показывает, где эвристики незаменимы.
"""

from __future__ import annotations

import random
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from .method_ilp import ilp_route
from .metrics import count_changeovers, validate_route
from .parser import load_batch

POOL = Path("real_data_qwen_rag4")
OUT = Path("route_optimizer_results_real")


def sample(pool, n, seed, tmp):
    rng = random.Random(seed)
    for f in rng.sample(pool, n):
        shutil.copy(f, tmp / f.name)
    return tmp


def main():
    pool = sorted(POOL.glob("*.json"))

    # --- демо-партия (12 деталей, 109 операций) ---
    batch = load_batch(OUT / "batch_json")
    route, status = ilp_route(batch, time_limit=600)
    validate_route(route, batch)
    demo = {"changeovers": count_changeovers(route), "status": status}
    pd.DataFrame([demo]).to_csv(OUT / "ilp_demo.csv", index=False, encoding="utf-8-sig")
    print("демо-партия ILP:", demo)

    # --- серии тех же размеров и seed'ов, что в experiment_series.csv ---
    rows = []
    for n_parts in (6, 10, 14, 18):
        for seed in range(5):
            tmp = Path(tempfile.mkdtemp(prefix="ilp_series_"))
            try:
                sample(pool, n_parts, 1000 * n_parts + seed, tmp)
                b = load_batch(tmp)
                r, st = ilp_route(b, time_limit=120)
                validate_route(r, b)
                rows.append({"n_parts": n_parts, "seed": seed,
                             "changeovers": count_changeovers(r), "status": st})
                print(n_parts, seed, count_changeovers(r), st, flush=True)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ilp_series.csv", index=False, encoding="utf-8-sig")
    print(df.groupby("n_parts")["changeovers"].mean().round(1).to_string())


if __name__ == "__main__":
    main()

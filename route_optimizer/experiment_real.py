"""Эксперимент на реальных данных фреймворка (Qwen-VL-Max, 4 коллажа, RAG).

Научный руководитель прислал ~1200 JSON-выходов. Из этого пула собираем
партии: демо на 12 деталях с Гантами, серии разных размеров для средних
и малые партии для сравнения с ILP. Всё сэмплируется с фиксированным
seed, так что результаты воспроизводимы.

Запуск из корня репозитория:
    python -m route_optimizer.experiment_real --pool real_data_qwen_rag4 --out route_optimizer_results_real
"""

from __future__ import annotations

import argparse
import random
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from .compat_graph import build_compatibility_graph, graph_stats, save_graph_png
from .experiment import METHOD_TITLES, evaluate_methods, save_series_chart
from .gantt import build_schedule, save_gantt_html
from .metrics import count_changeovers, validate_route
from .parser import load_batch
from .routing import ROUTE_BUILDERS


def sample_batch(pool: list[Path], n: int, seed: int, tmp: Path) -> Path:
    """Копирует случайные n файлов из пула во временный каталог."""
    rng = random.Random(seed)
    for f in rng.sample(pool, n):
        shutil.copy(f, tmp / f.name)
    return tmp


def main() -> None:
    ap = argparse.ArgumentParser(description="Эксперимент на реальных JSON фреймворка")
    ap.add_argument("--pool", default="real_data_qwen_rag4")
    ap.add_argument("--out", default="route_optimizer_results_real")
    ap.add_argument("--demo-parts", type=int, default=12)
    ap.add_argument("--skip-ilp", action="store_true")
    args = ap.parse_args()

    pool = sorted(Path(args.pool).glob("*.json"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"пул реальных техпроцессов: {len(pool)} файлов")

    # --- демо-партия: берём самые насыщенные детали (больше этапов),
    #     при равенстве — по имени, чтобы выборка была воспроизводимой ---
    from .parser import parse_process_json
    ranked = sorted(pool, key=lambda f: (-len(parse_process_json(f).operations), f.name))
    demo_dir = out / "batch_json"
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    demo_dir.mkdir()
    for f in ranked[: args.demo_parts]:
        shutil.copy(f, demo_dir / f.name)
    batch = load_batch(demo_dir)
    n_ops = sum(len(p.operations) for p in batch)
    print(f"демо-партия: {len(batch)} деталей, {n_ops} операций")

    graph = build_compatibility_graph(batch)
    stats = graph_stats(graph)
    save_graph_png(graph, str(out / "compatibility_graph.png"))
    print(f"граф: {stats['nodes']} вершин, {stats['equipment_groups']} станков")

    results = evaluate_methods(batch)
    results.to_csv(out / "experiment_results.csv", index=False, encoding="utf-8-sig")
    for method, builder in ROUTE_BUILDERS.items():
        route = builder(batch)
        save_gantt_html(build_schedule(route), str(out / f"gantt_{method}.html"),
                        f"Диаграмма Ганта — {METHOD_TITLES[method]} "
                        f"({count_changeovers(route)} переналадок), реальные данные Qwen-VL-Max")
    print(results[["title", "operations", "changeovers", "makespan_min",
                   "reduction_vs_naive_%"]].to_string(index=False))

    # --- серии: партии разных размеров, сэмплированные из пула ---
    rows = []
    for n_parts in (6, 10, 14, 18):
        for seed in range(5):
            tmp = Path(tempfile.mkdtemp(prefix="real_batch_"))
            try:
                sample_batch(pool, n_parts, 1000 * n_parts + seed, tmp)
                b = load_batch(tmp)
                for method, builder in ROUTE_BUILDERS.items():
                    route = builder(b)
                    validate_route(route, b)
                    rows.append({"n_parts": n_parts, "seed": seed, "method": method,
                                 "changeovers": count_changeovers(route)})
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    series = pd.DataFrame(rows)
    series.to_csv(out / "experiment_series.csv", index=False, encoding="utf-8-sig")
    save_series_chart(series, str(out / "experiment_chart.png"))
    mean_tbl = (series.groupby(["n_parts", "method"])["changeovers"].mean()
                .unstack()[["naive", "greedy", "graph"]].round(1))
    print("\nсредние переналадки по сериям (реальные данные):")
    print(mean_tbl.to_string())

    # --- ILP на малых партиях ---
    if not args.skip_ilp:
        from .method_ilp import ilp_route
        rows = []
        for n_parts in (3, 4, 5, 6):
            for seed in range(3):
                tmp = Path(tempfile.mkdtemp(prefix="real_ilp_"))
                try:
                    sample_batch(pool, n_parts, 2000 * n_parts + seed, tmp)
                    b = load_batch(tmp)
                    row = {"n_parts": n_parts, "seed": seed,
                           "operations": sum(len(p.operations) for p in b)}
                    for method, builder in ROUTE_BUILDERS.items():
                        row[method] = count_changeovers(builder(b))
                    route, status = ilp_route(b, time_limit=60)
                    validate_route(route, b)
                    row["ilp"] = count_changeovers(route)
                    row["ilp_status"] = status
                    rows.append(row)
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
        ilp_df = pd.DataFrame(rows)
        ilp_df.to_csv(out / "experiment_ilp.csv", index=False, encoding="utf-8-sig")
        print("\nILP на малых партиях (реальные данные):")
        print(ilp_df.to_string(index=False))


if __name__ == "__main__":
    main()

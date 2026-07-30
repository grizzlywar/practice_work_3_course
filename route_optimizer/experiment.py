"""Эксперимент: сравнение методов по числу переналадок.

Одна демонстрационная партия с диаграммами Ганта + серии случайных
партий разного размера для средних + сравнение с ILP на малых партиях.

Общая часть (Можеитов, Асатуров).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pandas as pd

from .compat_graph import build_compatibility_graph, graph_stats, save_graph_png
from .gantt import build_schedule, makespan_minutes, save_gantt_html
from .generate_batch import generate_batch
from .parser import Part, aggregate_batch, equipment_summary, load_batch
from .routing import ROUTE_BUILDERS, count_changeovers, validate_route

METHOD_TITLES = {
    "naive": "Наивный маршрут (детали по очереди)",
    "greedy": "Жадный алгоритм",
    "graph": "Графовый метод (группировка операций)",
}


def evaluate_methods(batch: list[Part]) -> pd.DataFrame:
    """Строит маршруты всеми методами и считает метрики."""
    rows = []
    naive_changeovers = None
    for method, builder in ROUTE_BUILDERS.items():
        route = builder(batch)
        validate_route(route, batch)   # уроним запуск, если маршрут кривой
        changeovers = count_changeovers(route)
        schedule = build_schedule(route)
        if method == "naive":
            naive_changeovers = changeovers
        rows.append({
            "method": method,
            "title": METHOD_TITLES[method],
            "operations": len(route),
            "changeovers": changeovers,
            "makespan_min": makespan_minutes(schedule),
        })
    df = pd.DataFrame(rows)
    df["reduction_vs_naive_%"] = (
        (naive_changeovers - df["changeovers"]) / max(naive_changeovers, 1) * 100
    ).round(1)
    return df


def run_series(equipment_csv: str | Path, sizes=(6, 10, 14, 18), seeds=range(5)) -> pd.DataFrame:
    """Серия: партии разных размеров, по несколько случайных генераций."""
    rows = []
    for n_parts in sizes:
        for seed in seeds:
            tmp = Path(tempfile.mkdtemp(prefix="c2ts_batch_"))
            try:
                generate_batch(tmp, n_parts=n_parts, seed=1000 * n_parts + seed,
                               equipment_csv=equipment_csv)
                batch = load_batch(tmp)
                df = evaluate_methods(batch)
                for _, r in df.iterrows():
                    rows.append({
                        "n_parts": n_parts, "seed": seed, "method": r["method"],
                        "changeovers": r["changeovers"],
                        "makespan_min": r["makespan_min"],
                    })
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    return pd.DataFrame(rows)


def save_series_chart(series: pd.DataFrame, path: str) -> None:
    """Столбчатая диаграмма: среднее число переналадок по методам и размерам партий."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pivot = series.pivot_table(index="n_parts", columns="method",
                               values="changeovers", aggfunc="mean")[["naive", "greedy", "graph"]]
    ax = pivot.plot(kind="bar", figsize=(9, 5.5), rot=0,
                    color=["#888888", "#4c78a8", "#2ca02c"])
    ax.set_xlabel("Число деталей в партии")
    ax.set_ylabel("Среднее число переналадок")
    ax.set_title("Число переналадок: наивный vs жадный vs графовый\n(среднее по 5 случайным партиям)")
    ax.legend(["Наивный", "Жадный", "Графовый"], title="Метод")
    ax.grid(axis="y", alpha=0.3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=160)


def run_ilp_comparison(equipment_csv: str | Path, sizes=(3, 4, 5, 6),
                       seeds=(0, 1, 2), time_limit: int = 60) -> pd.DataFrame:
    """Этап 2: ILP против эвристик на малых партиях.

    Статус Optimal = доказанный оптимум, иначе лучшее найденное за лимит.
    """
    from .method_ilp import ilp_route
    from .routing import ROUTE_BUILDERS

    rows = []
    for n_parts in sizes:
        for seed in seeds:
            tmp = Path(tempfile.mkdtemp(prefix="c2ts_ilp_"))
            try:
                generate_batch(tmp, n_parts=n_parts, seed=2000 * n_parts + seed,
                               equipment_csv=equipment_csv)
                batch = load_batch(tmp)
                row = {"n_parts": n_parts, "seed": seed,
                       "operations": sum(len(p.operations) for p in batch)}
                for method, builder in ROUTE_BUILDERS.items():
                    route = builder(batch)
                    validate_route(route, batch)
                    row[method] = count_changeovers(route)
                route, status = ilp_route(batch, time_limit=time_limit)
                validate_route(route, batch)
                row["ilp"] = count_changeovers(route)
                row["ilp_status"] = status
                rows.append(row)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    return pd.DataFrame(rows)


def run_experiment(out_dir: str | Path, n_parts: int = 12, seed: int = 42,
                   equipment_csv: str | Path = "example_material/equipment_tooling_base.csv",
                   batch_dir: str | Path | None = None, fast: bool = False) -> None:
    """Полный эксперимент, все артефакты сохраняются в out_dir.

    batch_dir — готовые JSON (например, реальные выходы фреймворка),
    иначе партия генерируется. fast=True — только демо-партия и Ганты,
    без серий и ILP (~10 секунд).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- партия ---
    if batch_dir is None:
        batch_dir = out / "batch_json"
        generate_batch(batch_dir, n_parts=n_parts, seed=seed, equipment_csv=equipment_csv)
        print(f"[1/6] Сгенерирована партия: {n_parts} деталей -> {batch_dir}")
    else:
        print(f"[1/6] Используется готовая партия из {batch_dir}")
    batch = load_batch(batch_dir)

    # --- агрегация ---
    agg = aggregate_batch(batch)
    agg.to_csv(out / "batch_operations.csv", index=False, encoding="utf-8-sig")
    eq_sum = equipment_summary(batch)
    eq_sum.to_csv(out / "equipment_summary.csv", index=False, encoding="utf-8-sig")
    print(f"[2/6] Агрегация: {len(agg)} операций, {len(eq_sum)} единиц оборудования")

    # --- граф совместимости ---
    graph = build_compatibility_graph(batch)
    stats = graph_stats(graph)
    save_graph_png(graph, str(out / "compatibility_graph.png"))
    print(f"[3/6] Граф совместимости: {stats['nodes']} вершин, "
          f"{stats['edges_total']} рёбер, {stats['equipment_groups']} групп оборудования")

    # --- маршруты, метрики, Гант ---
    results = evaluate_methods(batch)
    results.to_csv(out / "experiment_results.csv", index=False, encoding="utf-8-sig")
    for method, builder in ROUTE_BUILDERS.items():
        route = builder(batch)
        schedule = build_schedule(route)
        save_gantt_html(schedule, str(out / f"gantt_{method}.html"),
                        f"Диаграмма Ганта — {METHOD_TITLES[method]} "
                        f"({count_changeovers(route)} переналадок)")
    print(f"[4/6] Маршруты построены, диаграммы Ганта сохранены (gantt_*.html)")

    if fast:
        print("[5/6, 6/6] Пропущено (--fast): серия экспериментов и ILP")
    else:
        # --- серия экспериментов ---
        series = run_series(equipment_csv)
        series.to_csv(out / "experiment_series.csv", index=False, encoding="utf-8-sig")
        save_series_chart(series, str(out / "experiment_chart.png"))
        print(f"[5/6] Серия экспериментов завершена (experiment_series.csv, experiment_chart.png)")

        # --- этап 2: точный метод (ILP) на малых партиях ---
        ilp_df = run_ilp_comparison(equipment_csv)
        ilp_df.to_csv(out / "experiment_ilp.csv", index=False, encoding="utf-8-sig")
        print(f"[6/6] Сравнение с ILP завершено (experiment_ilp.csv)")
        print("\n===== Точный метод (ILP) на малых партиях =====")
        print(ilp_df.to_string(index=False))

    # --- итог в консоль ---
    print("\n===== Результаты на демонстрационной партии =====")
    print(results[["title", "operations", "changeovers", "makespan_min",
                   "reduction_vs_naive_%"]].to_string(index=False))

    if not fast:
        mean_tbl = (series.groupby(["n_parts", "method"])["changeovers"].mean()
                    .unstack()[["naive", "greedy", "graph"]].round(2))
        print("\n===== Среднее число переналадок (5 партий на размер) =====")
        print(mean_tbl.to_string())

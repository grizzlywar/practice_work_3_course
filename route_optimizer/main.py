"""Точка входа. Запуск из корня репозитория CAD2TechSpec:

    python -m route_optimizer.main --parts 12 --seed 42 --out route_optimizer_results

    # на готовых JSON (реальные выходы фреймворка):
    python -m route_optimizer.main --batch-dir results_no_rag/mistral_large_3 --out results
"""

from __future__ import annotations

import argparse

from .experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Оптимизация производственного маршрута партии деталей "
                    "(минимизация переналадок) на основе JSON-техпроцессов CAD2TechSpec."
    )
    parser.add_argument("--parts", type=int, default=12,
                        help="Число деталей в демонстрационной партии (по умолчанию 12)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Зерно генератора партии (по умолчанию 42)")
    parser.add_argument("--out", default="route_optimizer_results",
                        help="Каталог для результатов")
    parser.add_argument("--batch-dir", default=None,
                        help="Каталог с готовыми JSON техпроцессов (вместо генерации)")
    parser.add_argument("--equipment-csv", default="example_material/equipment_tooling_base.csv",
                        help="База оборудования CAD2TechSpec")
    parser.add_argument("--fast", action="store_true",
                        help="Быстрая демонстрация (~10 с): без серии экспериментов и ILP")
    args = parser.parse_args()

    run_experiment(
        out_dir=args.out,
        n_parts=args.parts,
        seed=args.seed,
        equipment_csv=args.equipment_csv,
        batch_dir=args.batch_dir,
        fast=args.fast,
    )


if __name__ == "__main__":
    main()

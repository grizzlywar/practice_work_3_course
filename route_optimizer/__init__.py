"""route_optimizer — оптимизация производственного маршрута партии деталей.

Берёт JSON-техпроцессы (формат выходов CAD2TechSpec), строит маршрут
с минимальным числом переналадок оборудования и рисует диаграмму Ганта.
Сделано в рамках производственной практики (Можеитов, Асатуров).
"""

from .parser import Operation, Part, load_batch, aggregate_batch
from .compat_graph import build_compatibility_graph, extract_equipment_groups
from .routing import (naive_route, greedy_route, graph_route,
                      count_changeovers, validate_route, ROUTE_BUILDERS)
from .gantt import build_schedule, save_gantt_html

__all__ = [
    "Operation", "Part", "load_batch", "aggregate_batch",
    "build_compatibility_graph", "extract_equipment_groups",
    "naive_route", "greedy_route", "graph_route",
    "count_changeovers", "validate_route",
    "build_schedule", "save_gantt_html",
]

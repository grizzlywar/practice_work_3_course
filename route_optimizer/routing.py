"""Общая точка входа к алгоритмам маршрутизации.

Сами методы лежат в отдельных файлах: method_naive (базовая линия),
method_greedy (Асатуров), method_graph (Можеитов), метрики — metrics.py.
"""

from __future__ import annotations

from .method_graph import graph_route
from .method_greedy import greedy_route
from .method_naive import naive_route
from .metrics import (
    changeover_cost_minutes,
    count_changeovers,
    validate_route,
)

ROUTE_BUILDERS = {
    "naive": naive_route,
    "greedy": greedy_route,
    "graph": graph_route,
}

__all__ = [
    "naive_route", "greedy_route", "graph_route",
    "count_changeovers", "changeover_cost_minutes", "validate_route",
    "ROUTE_BUILDERS",
]

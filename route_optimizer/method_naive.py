"""Наивный маршрут — базовая линия: детали по очереди, этапы по порядку.

Так выглядит производство «как есть», без оптимизации.
Общая часть (Можеитов, Асатуров).
"""

from __future__ import annotations

from .parser import Operation, Part


def naive_route(batch: list[Part]) -> list[Operation]:
    """Детали последовательно, этапы в технологическом порядке."""
    route: list[Operation] = []
    for part in batch:
        route.extend(sorted(part.operations, key=lambda o: o.stage_number))
    return route

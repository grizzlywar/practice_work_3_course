"""Жадный алгоритм построения маршрута.

Правило простое: держимся текущего станка, пока на нём есть готовые
операции; когда смена неизбежна — уходим на станок, где готовых операций
больше всего (чтобы подольше не переналаживаться снова).

Автор: Асатуров Максим.
"""

from __future__ import annotations

from collections import defaultdict

from .metrics import ReadyFront
from .parser import Operation, Part


def greedy_route(batch: list[Part]) -> list[Operation]:
    """Строит маршрут жадной эвристикой."""
    front = ReadyFront(batch)
    route: list[Operation] = []
    current_eq: str | None = None

    while not front.done():
        ready = front.ready_ops()
        same = [op for op in ready if op.equipment == current_eq]
        if same:
            # можно продолжить на том же станке; берём деталь с меньшим id,
            # чтобы результат был воспроизводимым
            op = min(same, key=lambda o: (o.part_id, o.stage_number))
        else:
            # переналадки не избежать — уходим туда, где больше всего работы
            count_by_eq: dict[str, int] = defaultdict(int)
            for o in ready:
                count_by_eq[o.equipment] += 1
            best_eq = max(count_by_eq, key=lambda e: (count_by_eq[e], e))
            candidates = [o for o in ready if o.equipment == best_eq]
            op = min(candidates, key=lambda o: (o.part_id, o.stage_number))
            current_eq = best_eq
        route.append(op)
        front.pop(op)
    return route

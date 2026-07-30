"""Модель переналадок и метрики качества маршрута.

Маршрут — перестановка всех операций партии, в которой у каждой детали
сохраняется порядок этапов. Переналадка — смена станка между соседними
операциями маршрута; их число C(R) и минимизируем. Каждая переналадка
стоит SETUP_MINUTES, так что общее время партии =
сумма длительностей операций + SETUP_MINUTES * C(R).

Автор: Асатуров Максим.
"""

from __future__ import annotations

from .parser import Operation, Part

# время одной переналадки, мин (то же значение в gantt.py)
SETUP_MINUTES = 20


def count_changeovers(route: list[Operation]) -> int:
    """Сколько раз в маршруте меняется станок между соседними операциями."""
    return sum(
        1 for prev, cur in zip(route, route[1:]) if prev.equipment != cur.equipment
    )


def changeover_cost_minutes(route: list[Operation],
                            setup_minutes: int = SETUP_MINUTES) -> int:
    """Суммарные потери времени на переналадки, мин."""
    return setup_minutes * count_changeovers(route)


def validate_route(route: list[Operation], batch: list[Part]) -> None:
    """Проверка маршрута: все операции ровно по разу и порядок этапов
    внутри каждой детали не нарушен. Падает с AssertionError, если нет."""
    expected = {op.uid for part in batch for op in part.operations}
    actual = [op.uid for op in route]
    assert len(actual) == len(set(actual)), "В маршруте есть повторяющиеся операции"
    assert set(actual) == expected, "Маршрут не совпадает с множеством операций партии"

    position = {uid: i for i, uid in enumerate(actual)}
    for part in batch:
        ops = sorted(part.operations, key=lambda o: o.stage_number)
        for prev, cur in zip(ops, ops[1:]):
            assert position[prev.uid] < position[cur.uid], (
                f"Нарушен порядок этапов детали {part.part_id}: "
                f"{prev.stage_number} должен идти раньше {cur.stage_number}"
            )


class ReadyFront:
    """Фронт готовых операций: следующий невыполненный этап каждой детали.

    Операция «готова», когда все предыдущие этапы её детали уже в маршруте.
    """

    def __init__(self, batch: list[Part]):
        self._queues: dict[str, list[Operation]] = {
            part.part_id: sorted(part.operations, key=lambda o: o.stage_number)
            for part in batch
        }
        self._cursor: dict[str, int] = {part.part_id: 0 for part in batch}

    def ready_ops(self) -> list[Operation]:
        """Операции, которые можно выполнить прямо сейчас."""
        front = []
        for pid, queue in self._queues.items():
            i = self._cursor[pid]
            if i < len(queue):
                front.append(queue[i])
        return front

    def pop(self, op: Operation) -> None:
        i = self._cursor[op.part_id]
        assert self._queues[op.part_id][i].uid == op.uid, "операция не готова"
        self._cursor[op.part_id] = i + 1

    def done(self) -> bool:
        return all(
            self._cursor[pid] >= len(q) for pid, q in self._queues.items()
        )

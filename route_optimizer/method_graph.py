"""Графовый метод: группы операций из графа совместимости + beam search.

Операции группируются по станкам (связные компоненты графа совместимости),
дальше ищем, в каком порядке выполнять группы. Переход в поиске —
«исчерпание» одной группы: делаем все её готовые операции, включая те,
что разблокируются по ходу. Каждый переход = блок без переналадок,
значит переналадок = блоков - 1. Поиск в ширину по числу блоков,
на каждом уровне держим beam_width лучших состояний — жадный выбор
одной группы застревает в локальных оптимумах, луч из нескольких
вариантов это лечит.

Автор: Можеитов Матвей.
"""

from __future__ import annotations

from .compat_graph import build_compatibility_graph, extract_equipment_groups
from .parser import Operation, Part


def graph_route(batch: list[Part], beam_width: int = 8) -> list[Operation]:
    """Строит маршрут графовым методом."""
    graph = build_compatibility_graph(batch)
    groups = extract_equipment_groups(graph)          # станок -> [uid операций]
    group_sets = {eq: frozenset(uids) for eq, uids in groups.items()}

    queues: dict[str, list[Operation]] = {
        part.part_id: sorted(part.operations, key=lambda o: o.stage_number)
        for part in batch
    }
    part_ids = sorted(queues)
    total_ops = sum(len(q) for q in queues.values())

    def exhaust(cursors: dict[str, int], uids: frozenset[str]):
        """Выполняет все доступные операции группы, возвращает
        (новые курсоры, список выполненных операций)."""
        cur = dict(cursors)
        emitted: list[Operation] = []
        progressed = True
        while progressed:
            progressed = False
            for pid in part_ids:
                i = cur[pid]
                queue = queues[pid]
                while i < len(queue) and queue[i].uid in uids:
                    emitted.append(queue[i])
                    i += 1
                    progressed = True
                cur[pid] = i
        return cur, emitted

    # состояние: (курсоры по деталям, сколько операций сделано, маршрут)
    start = {pid: 0 for pid in part_ids}
    beam: list[tuple[dict[str, int], int, list[Operation]]] = [(start, 0, [])]

    while True:
        candidates: dict[tuple, tuple[dict[str, int], int, list[Operation]]] = {}
        for cursors, done, route in beam:
            for eq, uids in sorted(group_sets.items()):
                new_cursors, emitted = exhaust(cursors, uids)
                if not emitted:
                    continue          # у этой группы сейчас нет готовых операций
                state = (new_cursors, done + len(emitted), route + emitted)
                if state[1] == total_ops:
                    # дошли до конца первыми = меньше всего блоков
                    return state[2]
                key = tuple(new_cursors[pid] for pid in part_ids)
                prev = candidates.get(key)
                if prev is None or state[1] > prev[1]:
                    candidates[key] = state
        assert candidates, "поиск зашёл в тупик — в партии что-то не так"
        # оставляем beam_width состояний с наибольшим прогрессом
        beam = sorted(candidates.values(), key=lambda s: -s[1])[:beam_width]

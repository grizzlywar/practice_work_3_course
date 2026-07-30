"""Точный метод — ILP (PuLP + CBC), блочная постановка.

Маршрут = последовательность блоков, внутри блока один станок,
переналадки только между блоками. Минимизируем число непустых блоков
(переналадок = блоков - 1). Переменные: w[b,e] — станок блока,
a[o,b] — назначение операции в блок, u[b] — блок непустой.
Ограничения: операция ровно в одном блоке своего станка, порядок
этапов детали не убывает по блокам, соседние блоки на разных станках.

Верхнюю границу числа блоков и стартовое решение берём из графовой
эвристики. Задача NP-трудная, так что метод для малых партий;
статус Optimal = доказанный оптимум, при таймауте вернётся лучшее
найденное (или эвристика, если решатель ничего не нашёл).

Делали вместе (этап 2).
"""

from __future__ import annotations

import warnings

import pulp

# CBC на Windows предупреждает про warmStart без keepFiles — не влияет на решение
warnings.filterwarnings("ignore", message=".*warmStart requires keepFiles.*")

from .method_graph import graph_route
from .metrics import count_changeovers
from .parser import Operation, Part


def ilp_route(batch: list[Part], time_limit: int = 120,
              max_blocks: int | None = None) -> tuple[list[Operation], str]:
    """Маршрут точным методом. Возвращает (маршрут, статус решателя)."""
    ops = [op for part in batch for op in sorted(part.operations,
                                                 key=lambda o: o.stage_number)]
    equipment = sorted({op.equipment for op in ops})

    # верхняя граница: решение графового метода всегда допустимо
    heuristic = graph_route(batch)
    ub_blocks = count_changeovers(heuristic) + 1
    B = min(max_blocks or ub_blocks, ub_blocks)
    blocks = range(1, B + 1)
    # нижняя граница: каждый используемый станок занимает >= 1 блока
    lb_blocks = len(equipment)

    prob = pulp.LpProblem("min_changeovers", pulp.LpMinimize)

    w = pulp.LpVariable.dicts("w", (blocks, equipment), cat="Binary")
    a = pulp.LpVariable.dicts("a", ([op.uid for op in ops], blocks), cat="Binary")
    u = pulp.LpVariable.dicts("u", blocks, cat="Binary")

    # целевая функция: минимум непустых блоков
    prob += pulp.lpSum(u[b] for b in blocks)
    # границы целевой функции
    prob += pulp.lpSum(u[b] for b in blocks) >= lb_blocks
    for b in blocks:
        if b <= lb_blocks:
            prob += u[b] == 1   # первые lb блоков заведомо непустые

    for op in ops:
        # операция ровно в одном блоке, и только своего станка
        prob += pulp.lpSum(a[op.uid][b] for b in blocks) == 1
        for b in blocks:
            prob += a[op.uid][b] <= w[b][op.equipment]

    for b in blocks:
        # у блока максимум один станок; заодно связываем с признаком непустоты
        prob += pulp.lpSum(w[b][e] for e in equipment) == u[b]
    for b in list(blocks)[:-1]:
        # непустые блоки идут подряд с начала
        prob += u[b] >= u[b + 1]
        # соседние блоки на одном станке не имеют смысла — их можно слить
        for e in equipment:
            prob += w[b][e] + w[b + 1][e] <= 1

    # порядок этапов внутри детали: номер блока не убывает
    def block_index(uid: str):
        return pulp.lpSum(b * a[uid][b] for b in blocks)

    for part in batch:
        seq = sorted(part.operations, key=lambda o: o.stage_number)
        for prev, cur in zip(seq, seq[1:]):
            prob += block_index(prev.uid) <= block_index(cur.uid)

    # warm start: скармливаем решателю готовое решение графовой эвристики,
    # разбитое на блоки — иначе CBC долго ищет первое допустимое
    heur_blocks: list[tuple[str, list[Operation]]] = []
    for op in heuristic:
        if heur_blocks and heur_blocks[-1][0] == op.equipment:
            heur_blocks[-1][1].append(op)
        else:
            heur_blocks.append((op.equipment, [op]))
    for b in blocks:
        u[b].setInitialValue(1 if b <= len(heur_blocks) else 0)
        for e in equipment:
            w[b][e].setInitialValue(0)
    for uid_list in ([o.uid for o in ops],):
        for uid in uid_list:
            for b in blocks:
                a[uid][b].setInitialValue(0)
    for b, (eq, block_ops) in enumerate(heur_blocks, start=1):
        w[b][eq].setInitialValue(1)
        for op in block_ops:
            a[op.uid][b].setInitialValue(1)

    solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit, warmStart=True)
    prob.solve(solver)
    status = pulp.LpStatus[prob.status]

    if status not in ("Optimal", "Not Solved", "Undefined"):
        return heuristic, f"fallback ({status})"

    # собираем маршрут из решения
    try:
        assigned: dict[str, int] = {}
        for op in ops:
            b_star = max(blocks, key=lambda b: pulp.value(a[op.uid][b]) or 0)
            if (pulp.value(a[op.uid][b_star]) or 0) < 0.5:
                return heuristic, f"fallback (no assignment, {status})"
            assigned[op.uid] = b_star
        # внутри блока станок один, так что порядок свободный —
        # сортируем по детали и номеру этапа
        route = sorted(ops, key=lambda o: (assigned[o.uid], o.part_id, o.stage_number))
    except Exception:
        return heuristic, f"fallback (extract error, {status})"

    # на всякий случай: хуже эвристики не отдаём
    if count_changeovers(route) > count_changeovers(heuristic):
        return heuristic, f"heuristic better ({status})"
    return route, status

"""Граф совместимости операций.

Вершины — операции партии. Сильное ребро = операции на одном станке,
между ними не нужна переналадка. Слабое ребро = однотипные этапы на
разных станках (пригодилось для анализа и картинки). Группы операций
достаём как связные компоненты по сильным рёбрам: одна группа = один станок.

Автор: Можеитов Матвей.
"""

from __future__ import annotations

from collections import defaultdict

import networkx as nx

from .parser import Operation, Part, all_operations

# Веса рёбер графа совместимости
W_SAME_EQUIPMENT = 3.0   # сильная связь: одно оборудование -> нет переналадки
W_SAME_STAGE_TYPE = 0.5  # слабая связь: однотипные этапы на разных станках


def build_compatibility_graph(batch: list[Part]) -> nx.Graph:
    """Строит граф совместимости для всех операций партии."""
    ops = all_operations(batch)
    g = nx.Graph()
    for op in ops:
        g.add_node(
            op.uid,
            part_id=op.part_id,
            stage_number=op.stage_number,
            stage_name=op.stage_name,
            equipment=op.equipment,
            n_steps=op.n_steps,
        )

    # Индексируем операции по оборудованию и по типу этапа
    by_equipment: dict[str, list[Operation]] = defaultdict(list)
    by_stage_type: dict[str, list[Operation]] = defaultdict(list)
    for op in ops:
        by_equipment[op.equipment].append(op)
        by_stage_type[op.stage_name.strip().lower()].append(op)

    # клика внутри каждой группы станка
    for group in by_equipment.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                g.add_edge(group[i].uid, group[j].uid,
                           weight=W_SAME_EQUIPMENT, kind="same_equipment")

    # однотипные этапы на разных станках — слабая связь
    for group in by_stage_type.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if a.equipment != b.equipment and not g.has_edge(a.uid, b.uid):
                    g.add_edge(a.uid, b.uid,
                               weight=W_SAME_STAGE_TYPE, kind="same_stage_type")
    return g


def extract_equipment_groups(graph: nx.Graph) -> dict[str, list[str]]:
    """Группы операций по станкам: связные компоненты по сильным рёбрам.

    Возвращает словарь оборудование -> список uid операций.
    """
    strict = nx.Graph()
    strict.add_nodes_from(graph.nodes(data=True))
    strict.add_edges_from(
        (u, v) for u, v, d in graph.edges(data=True) if d.get("kind") == "same_equipment"
    )
    groups: dict[str, list[str]] = {}
    for component in nx.connected_components(strict):
        uids = sorted(component)
        equipment = graph.nodes[uids[0]]["equipment"]
        groups.setdefault(equipment, []).extend(uids)
    return groups


def graph_stats(graph: nx.Graph) -> dict:
    """Статистика графа для консоли и отчёта."""
    same_eq = sum(1 for *_, d in graph.edges(data=True) if d.get("kind") == "same_equipment")
    same_type = graph.number_of_edges() - same_eq
    return {
        "nodes": graph.number_of_nodes(),
        "edges_total": graph.number_of_edges(),
        "edges_same_equipment": same_eq,
        "edges_same_stage_type": same_type,
        "equipment_groups": len(extract_equipment_groups(graph)),
    }


def save_graph_png(graph: nx.Graph, path: str) -> None:
    """Картинка графа, вершины раскрашены по станкам."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    equipment_list = sorted({d["equipment"] for _, d in graph.nodes(data=True)})
    cmap = plt.cm.get_cmap("tab20", max(len(equipment_list), 1))
    color_of = {eq: cmap(i) for i, eq in enumerate(equipment_list)}

    pos = nx.spring_layout(graph, weight="weight", seed=42, k=0.6)
    fig, ax = plt.subplots(figsize=(14, 10))

    strong = [(u, v) for u, v, d in graph.edges(data=True) if d.get("kind") == "same_equipment"]
    weak = [(u, v) for u, v, d in graph.edges(data=True) if d.get("kind") == "same_stage_type"]
    nx.draw_networkx_edges(graph, pos, edgelist=weak, alpha=0.15, width=0.6, ax=ax)
    nx.draw_networkx_edges(graph, pos, edgelist=strong, alpha=0.5, width=1.4, ax=ax)
    node_colors = [color_of[graph.nodes[n]["equipment"]] for n in graph.nodes]
    nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=130, ax=ax)

    handles = [plt.Line2D([0], [0], marker="o", linestyle="", color=color_of[eq],
                          label=eq[:45]) for eq in equipment_list]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    ax.set_title("Граф совместимости операций (цвет = оборудование)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

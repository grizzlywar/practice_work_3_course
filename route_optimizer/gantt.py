"""Интерактивная диаграмма Ганта маршрута (Plotly, HTML).

Операции идут последовательно, длительность оцениваем по числу шагов
этапа, на смену станка добавляем время переналадки. Строки — станки,
цвет — детали, красная штриховка — переналадки; в hover видно этап,
шаги и оснастку.

Общая часть (Можеитов, Асатуров).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .parser import Operation

# Модель времени (минуты)
BASE_OP_MINUTES = 8       # фиксированная часть операции
PER_STEP_MINUTES = 4      # добавка за каждый шаг этапа
CHANGEOVER_MINUTES = 20   # длительность переналадки оборудования
START = datetime(2026, 7, 1, 8, 0)  # условное начало смены


def op_duration_minutes(op: Operation) -> int:
    return BASE_OP_MINUTES + PER_STEP_MINUTES * max(op.n_steps, 1)


def build_schedule(route: list[Operation]) -> pd.DataFrame:
    """Разворачивает маршрут в расписание.

    Возвращает DataFrame: по строке на операцию и на каждую переналадку
    (kind = "operation" | "changeover") с колонками start/finish/equipment/part.
    """
    rows = []
    t = START
    prev_eq: str | None = None
    for op in route:
        if prev_eq is not None and op.equipment != prev_eq:
            rows.append({
                "kind": "changeover",
                "task": "Переналадка",
                "part": "— переналадка —",
                "stage": "",
                "equipment": op.equipment_raw or op.equipment,
                "start": t,
                "finish": t + timedelta(minutes=CHANGEOVER_MINUTES),
                "details": f"Переналадка на: {op.equipment_raw or op.equipment}",
            })
            t += timedelta(minutes=CHANGEOVER_MINUTES)
        dur = op_duration_minutes(op)
        rows.append({
            "kind": "operation",
            "task": f"{op.part_id} · этап {op.stage_number}",
            "part": op.part_id,
            "stage": f"{op.stage_number}. {op.stage_name}",
            "equipment": op.equipment_raw or op.equipment,
            "start": t,
            "finish": t + timedelta(minutes=dur),
            "details": (
                f"Деталь: {op.part_name}<br>Этап: {op.stage_number}. {op.stage_name}"
                f"<br>Шагов: {op.n_steps}"
                + (f"<br>Оснастка: {', '.join(op.tooling)}" if op.tooling else "")
            ),
        })
        t += timedelta(minutes=dur)
        prev_eq = op.equipment
    return pd.DataFrame(rows)


def makespan_minutes(schedule: pd.DataFrame) -> int:
    # общее время маршрута с учётом переналадок
    return int((schedule["finish"].max() - schedule["start"].min()).total_seconds() // 60)


def save_gantt_html(schedule: pd.DataFrame, path: str, title: str) -> None:
    """Сохраняет интерактивную диаграмму Ганта в HTML-файл."""
    ops = schedule[schedule["kind"] == "operation"]
    chg = schedule[schedule["kind"] == "changeover"]

    fig = px.timeline(
        ops,
        x_start="start",
        x_end="finish",
        y="equipment",
        color="part",
        hover_name="task",
        custom_data=["details"],
        title=title,
    )
    fig.update_traces(hovertemplate="%{customdata[0]}<extra>%{hovertext}</extra>")

    # Переналадки — красные штрихованные блоки на строке нового оборудования
    if not chg.empty:
        fig.add_trace(go.Bar(
            base=chg["start"],
            x=(chg["finish"] - chg["start"]).dt.total_seconds() * 1000,
            y=chg["equipment"],
            orientation="h",
            name="Переналадка",
            marker=dict(color="rgba(214,39,40,0.55)",
                        pattern=dict(shape="/", fgcolor="rgba(140,20,20,0.9)")),
            hovertext=chg["details"],
            hoverinfo="text",
        ))

    fig.update_yaxes(autorange="reversed", title="Оборудование")
    fig.update_xaxes(title="Время")
    fig.update_layout(
        barmode="overlay",
        legend_title="Деталь",
        font=dict(size=12),
        height=420 + 22 * ops["equipment"].nunique(),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    fig.write_html(path, include_plotlyjs="cdn")

"""Recompute ЧП3 tables and the chart from saved journals. No network, no key.

python -m evals.cp3.analyze results/checkpoint-3
"""

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

ASSUMPTIONS = Path(__file__).with_name("assumptions.json")
LEVELS = (50, 90, 95)


def quantile(values, level):
    """Nearest rank: the smallest value with at least level % of the sample at or below it."""
    ordered = sorted(values)
    return ordered[max(1, ceil(level * len(ordered) / 100)) - 1]


def cost_usd(calls, price):
    """The billed amount when the gateway reports it, else tokens times the tariff.

    Cached tokens are charged once, at the cache rate. A failed call adds nothing.
    """
    micro_usd = 0.0
    for call in calls:
        if call.get("billed_usd"):  # zero or missing: use the tariff
            micro_usd += call["billed_usd"] * 1_000_000
        elif call["input_tokens"] is not None:
            fresh = call["input_tokens"] - call["cached_tokens"]
            micro_usd += fresh * price["input"] + call["cached_tokens"] * price["cached"]
            micro_usd += call["output_tokens"] * price["output"]
    return micro_usd / 1_000_000


def summarize(journal):
    """Totals for one model, with costs recomputed from the calls in the journal."""
    rows = journal["rows"]
    price = journal["config"]["model"]["price_usd_per_mtok"]
    solved = sum(r["solved"] for r in rows)
    cost = sum(cost_usd(r["calls"], price) for r in rows)
    metrics = {
        "Время, с": [r["seconds"] for r in rows],
        "Входные токены": [r["input_tokens"] for r in rows],
        "Выходные токены": [r["output_tokens"] for r in rows],
        "Всего токенов": [r["input_tokens"] + r["output_tokens"] for r in rows],
    }
    return {
        "id": journal["config"]["model"]["id"],
        "open_source": journal["config"]["model"]["open_source"],
        "runs": len(rows),
        "solved": solved,
        "cost_usd": cost,
        "cost_per_solved_usd": cost / solved if solved else None,
        "quantiles": {
            k: [median(v) if q == 50 else quantile(v, q) for q in LEVELS]
            for k, v in metrics.items()
        },
        "draft_rejected": sum(r["status"] == "completed" and not r["draft_ok"] for r in rows),
        "context_failed": sum(not r["context_score"] for r in rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "calls": sum(len(r["calls"]) for r in rows),
        "failed_calls": sum(not c["ok"] for r in rows for c in r["calls"]),
        "calls_without_usage": sum(r["calls_without_usage"] for r in rows),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "cached_tokens": sum(r["cached_tokens"] for r in rows),
    }


def server_model(server, summary, rate):
    """Monthly fixed cost, extra cost per solved task and capacity of one server."""
    runs_per_solved = summary["runs"] / summary["solved"]
    inputs = summary["input_tokens"] / summary["runs"]
    output = summary["output_tokens"] / summary["runs"]
    read = inputs / server["input_tokens_per_second"]
    write = output / server["output_tokens_per_second"]
    # Rates from one benchmark run were reached at the same time, so the slower stream decides.
    busy = max(read, write) if server["rates_measured_together"] else read + write
    per_solved = busy * runs_per_solved
    seconds = server["hours_per_month"] * 3600 * server["max_utilization"]
    capacity = seconds / server["peak_to_average"] / per_solved
    power_hours = server["hours_per_month"]
    idle = server["idle_kw"] * power_hours * server["electricity_rub_kwh"] * server["pue"]
    fixed = (
        server["purchase_usd"] * rate / server["lifetime_months"]
        + server["hosting_rub_month"]
        + server["maintenance_rub_month"]
        + idle
    )
    extra_kw = server["load_kw"] - server["idle_kw"]
    variable = extra_kw * per_solved / 3600 * server["electricity_rub_kwh"] * server["pue"]
    return {
        "fixed_rub": fixed,
        "variable_rub": variable,
        "capacity": capacity,
        "seconds_per_solved": per_solved,
    }


def server_cost(model, tasks):
    servers = max(1, ceil(tasks / model["capacity"]))
    return servers * model["fixed_rub"] + tasks * model["variable_rub"]


def api_unit_rub(summary, assumptions):
    """API price of one solved task in roubles, including the fee on credit purchases."""
    fee = 1 + assumptions["api_fee_share"]
    return summary["cost_per_solved_usd"] * assumptions["usd_rub"] * fee


def cheaper_ranges(model, api_per_task, api_fixed=0.0, max_servers=20):
    """Load intervals (tasks per month) where owning servers beats the API price."""
    ranges = []
    margin = api_per_task - model["variable_rub"]
    if margin <= 0:
        return ranges
    for servers in range(1, max_servers + 1):
        low, high = (servers - 1) * model["capacity"], servers * model["capacity"]
        even = (servers * model["fixed_rub"] - api_fixed) / margin
        if even < high:
            start = max(low, even)
            if ranges and abs(ranges[-1][1] - start) < 1e-6:
                ranges[-1][1] = high
            else:
                ranges.append([start, high])
    return ranges


def number(value, digits=0):
    return f"{value:,.{digits}f}".replace(",", " ")


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def render(journals, assumptions):
    rate = assumptions["usd_rub"]
    load = assumptions["load"]["tasks_per_month"]
    fixed = assumptions["api_fixed_rub_month"]
    summaries = [summarize(j) for j in journals]
    out = ["# ЧП3 · Расчётные таблицы\n"]
    out.append(
        "Файл создаётся командой `python -m evals.cp3.analyze results/checkpoint-3`. "
        f"Курс {rate} ₽/$ на {assumptions['usd_rub_date']}. "
        "p50 — медиана, p90 и p95 — метод ближайшего ранга, по всем запускам модели.\n"
    )

    out.append("## Квантили за запуск\n")
    for s in summaries:
        statuses = ", ".join(f"{k}: {v}" for k, v in sorted(s["statuses"].items()))
        out.append(f"### {s['id']}\n")
        out.append(
            f"Запусков {s['runs']}, вызовов модели {s['calls']}, неудачных вызовов "
            f"{s['failed_calls']}, вызовов без данных о токенах {s['calls_without_usage']}. "
            f"Статусы: {statuses}. Контекст собран неверно или не собран: {s['context_failed']}, "
            f"черновик отклонён правилом: {s['draft_rejected']}.\n"
        )
        rows = [
            [name, *(number(v, 1 if name == "Время, с" else 0) for v in values)]
            for name, values in s["quantiles"].items()
        ]
        out.append(table(["Показатель за запуск", "p50", "p90", "p95"], rows))

    out.append("## Стоимость решения задачи по API\n")
    rows = []
    for s in summaries:
        unit = s["cost_per_solved_usd"]
        rows.append(
            [
                s["id"],
                "да" if s["open_source"] else "нет",
                s["runs"],
                s["solved"],
                number(s["cost_usd"] * rate, 2),
                number(unit * rate, 3) if unit is not None else "нельзя оценить",
            ]
        )
    header = ["Модель", "Открытые веса", "Запусков", "Решено", "Расходы на набор, ₽"]
    out.append(table(header + ["Переменные на решённую, ₽"], rows))

    out.append(f"## Месячный бюджет при {number(load)} решённых задач\n")
    rows = []
    for s in summaries:
        if s["solved"]:
            total = load * api_unit_rub(s, assumptions) + fixed
            rows.append([s["id"], number(total, 0), number(total / load, 3)])
    out.append(table(["Модель", "В месяц, ₽", "Полная стоимость задачи, ₽"], rows))

    out.append("## Пример расчёта по журналу\n")
    journal, row = next((j, r) for j in journals for r in j["rows"] if r["solved"])
    price = journal["config"]["model"]["price_usd_per_mtok"]
    out.append(
        f"Модель {row['model']}, пример `{row['example_id']}`, повтор {row['repeat']}. "
        f"Цены за 1 млн токенов: вход ${price['input']}, кэш ${price['cached']}, "
        f"выход ${price['output']}.\n"
    )
    calls = [
        [c["stage"], c["input_tokens"], c["cached_tokens"], c["output_tokens"],
         f"{cost_usd([c], price):.8f}"]
        for c in row["calls"]
    ]  # fmt: skip
    out.append(table(["Этап", "Вход", "из них кэш", "Выход", "Списано, $"], calls))
    total = cost_usd(row["calls"], price)
    out.append(
        "Стоимость вызова берётся из ответа шлюза (фактическое списание). Без неё: "
        "((вход − кэш) × цена входа + кэш × цена кэша + выход × цена выхода) / 1 000 000. "
        f"Итого за запуск ${total:.8f} = {total * rate:.4f} ₽.\n"
    )

    cheapest = min((s for s in summaries if s["solved"]), key=lambda s: s["cost_per_solved_usd"])
    by_id = {s["id"]: s for s in summaries}
    models = []
    for server in assumptions["servers"]:
        local = by_id.get(server["model"])
        if not local or not local["solved"]:
            out.append(f"## Свой сервер: {server['model']}\n\nНет решённых задач, расчёт невозможен.\n")
            continue
        model = server_model(server, local, rate)
        models.append((server, local, model))
        out.append(f"## Свой сервер: {server['model']}\n")
        out.append(
            table(
                ["Показатель", "Значение"],
                [
                    ["Конфигурация", server["name"]],
                    ["Постоянные расходы одного сервера, ₽/мес", number(model["fixed_rub"])],
                    ["Электричество под нагрузкой, ₽/задача", f"{model['variable_rub']:.4f}"],
                    ["Время сервера на решённую задачу, с", f"{model['seconds_per_solved']:.3f}"],
                    ["Мощность одного сервера, решённых задач/мес", number(model["capacity"])],
                    [f"Расходы при {number(load)} задач, ₽/мес", number(server_cost(model, load))],
                ],
            )
        )
        rest = [s for s in summaries if s["solved"] and s not in (local, cheapest)]
        pairs = [("той же моделью по API", local), ("самым дешёвым API", cheapest)]
        for label, s in pairs + [("другим API", s) for s in rest]:
            ranges = cheaper_ranges(model, api_unit_rub(s, assumptions), fixed)
            if ranges:
                text = "; ".join(f"{number(a)} – {number(b)}" for a, b in ranges[:4])
                if len(ranges) > 4:
                    text += f"; и ещё {len(ranges) - 4} интервалов (проверено до 20 серверов)"
                text = f"сервер дешевле при нагрузке (задач в месяц): {text}"
            else:
                text = "в пределах до 20 серверов экономии нет"
            out.append(f"- Сравнение с {label} ({s['id']}): {text}.")
        out.append("")

    out.append("## Цена API, при которой сервер окупается\n")
    out.append(
        "Берётся один полностью загруженный сервер. Он выгоднее, только если решённая задача "
        "по API стоит дороже этого порога.\n"
    )
    rows = []
    for server, local, model in models:
        threshold = model["fixed_rub"] / model["capacity"] + model["variable_rub"]
        same, low = (api_unit_rub(s, assumptions) for s in (local, cheapest))
        rows.append(
            [
                server["model"],
                number(model["capacity"]),
                number(threshold, 2),
                number(threshold / same),
                number(threshold / low),
            ]
        )
    header = ["Сервер", "Задач в месяц при полной загрузке", "Порог, ₽ за задачу"]
    out.append(table(header + ["Дороже той же модели по API, раз", "Дороже самого дешёвого API, раз"], rows))

    out.append("## Чувствительность к нагрузке, ₽ в месяц\n")
    loads = assumptions["load"]["sensitivity"]
    rows = [
        [f"API: {s['id']}", *(number(n * api_unit_rub(s, assumptions) + fixed) for n in loads)]
        for s in summaries
        if s["solved"]
    ]
    rows += [
        [f"Сервер: {sv['model']}", *(number(server_cost(m, n)) for n in loads)]
        for sv, _, m in models
    ]
    out.append(table(["Вариант", *(f"{number(n)} задач" for n in loads)], rows))
    return "\n".join(out) + "\n", summaries, models


def chart(path, summaries, models, assumptions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    load = assumptions["load"]["tasks_per_month"]
    fixed = assumptions["api_fixed_rub_month"]
    caps = [m["capacity"] for _, _, m in models]
    high = max([load * 10] + [c * 3 for c in caps])
    xs = sorted(
        {10 ** (2 + i * (ceil_log(high) - 2) / 600) for i in range(601)}
        | {c * k + d for c in caps for k in (1, 2, 3) for d in (-1, 1)}
    )
    fig, ax = plt.subplots(figsize=(12, 8), dpi=140)
    for s in summaries:
        if s["solved"]:
            unit = api_unit_rub(s, assumptions)
            ax.plot(xs, [fixed + x * unit for x in xs], label=f"API: {s['id']}")
    cheapest = min((s for s in summaries if s["solved"]), key=lambda s: s["cost_per_solved_usd"])
    no_crossing = []
    styles = (("black", "-", 4.5), ("orange", "--", 2.0), ("brown", "-", 2.0))
    for (server, local, model), (color, dash, width) in zip(models, styles):
        name = server["model"]
        ax.plot(
            xs,
            [server_cost(model, x) for x in xs],
            color=color,
            linestyle=dash,
            linewidth=width,
            label=f"Свой сервер: {name}",
        )
        ax.axvline(
            model["capacity"],
            color=color,
            linestyle=":",
            label=f"Предел одного сервера {name}: {number(model['capacity'])}",
        )
        for s in summaries:
            if not s["solved"]:
                continue
            unit = api_unit_rub(s, assumptions)
            ranges = cheaper_ranges(model, unit, fixed)
            for x, _ in ranges[:1]:
                y = fixed + x * unit
                ax.plot(x, y, "o", color="red", markersize=7, zorder=5)
                ax.annotate(
                    f"{number(x)}: сервер {name.split('/')[-1]}\nдешевле API {s['id']}",
                    (x, y), textcoords="offset points", xytext=(-15, 95), ha="right",
                    fontsize=9, color="red", bbox={"facecolor": "white", "edgecolor": "none"},
                    arrowprops={"arrowstyle": "->", "color": "red"},
                )  # fmt: skip
        same = cheaper_ranges(model, api_unit_rub(local, assumptions), fixed)
        low = cheaper_ranges(model, api_unit_rub(cheapest, assumptions), fixed)
        if not same and not low:
            no_crossing.append(name)
    if no_crossing:
        ax.text(
            0.015, 0.975,
            "Нет пересечения ни с той же моделью по API, ни с самым дешёвым API\n"
            f"({cheapest['id']}) для серверов: {', '.join(no_crossing)}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "gray", "alpha": 0.9},
        )  # fmt: skip
    ax.axvline(load, color="green", linestyle="--", label=f"Ожидаемая нагрузка {number(load)}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(100, xs[-1])
    ax.set_xlabel("Решённых задач в месяц")
    ax.set_ylabel("Полные расходы за месяц, ₽")
    ax.set_title("ЧП3: расходы на API и на собственный сервер (обе оси логарифмические)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def ceil_log(value):
    power = 0
    while 10**power < value:
        power += 1
    return power


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory with runs/*.json")
    args = parser.parse_args(argv)
    paths = sorted((args.directory / "runs").glob("*.json"))
    if not paths:
        parser.error("No journals found")
    journals = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    assumptions = json.loads(ASSUMPTIONS.read_text(encoding="utf-8"))
    text, summaries, models = render(journals, assumptions)
    (args.directory / "tables.md").write_text(text, encoding="utf-8", newline="\n")
    chart(args.directory / "costs.png", summaries, models, assumptions)
    print(f"Wrote {args.directory / 'tables.md'} and {args.directory / 'costs.png'}")


if __name__ == "__main__":
    main()

"""Second pipeline stage: a draft for a support employee. Nothing is written to the shop."""

import json
import re

from agent.loop import POLICY

ORDER_ID = re.compile(r"#W\d+")

INSTRUCTIONS = """Ты готовишь черновик для сотрудника поддержки по собранному контексту.
Изменять заказы нельзя. Вызови submit_draft ровно один раз, без обычного текста.
Для каждой части контекста добавь один элемент items с тем же intent и номерами её заказов:
- lookup_order с outcome=found: kind=reply (это ответ, а не заявка);
- cancel_order или return_item с outcome=found: kind=request (черновик заявки);
- outcome=ambiguous: kind=clarify (вопрос покупателю о выборе);
- остальные случаи: kind=reply (ответ покупателю).
В message напиши по-русски сам черновик: назови каждый заказ из items и никаких других.
Не выдумывай причину отмены и способ возврата денег: если они не названы, попроси их указать.
Не сообщай, что действие уже выполнено."""

TOOL = {
    "type": "function",
    "function": {
        "name": "submit_draft",
        "description": "Отдать сотруднику черновик.",
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "intent": {
                                "type": "string",
                                "enum": ["lookup_order", "cancel_order", "return_item"],
                            },
                            "kind": {"type": "string", "enum": ["request", "clarify", "reply"]},
                            "order_ids": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["intent", "kind", "order_ids"],
                        "additionalProperties": False,
                    },
                },
                "message": {"type": "string"},
            },
            "required": ["items", "message"],
            "additionalProperties": False,
        },
    },
}


def expected_items(context):
    """Predefined success rule, derived only from the accepted finish_context call."""
    items = []
    for part in context["parts"]:
        if part["outcome"] == "ambiguous":
            kind = "clarify"
        elif part["outcome"] == "found" and part["intent"] != "lookup_order":
            kind = "request"
        else:
            kind = "reply"
        orders = sorted({m["order_id"] for m in part["matches"]})
        items.append((part["intent"], kind, orders))
    return sorted(items)


def check_draft(draft, context):
    try:
        items = sorted(
            (i["intent"], i["kind"], sorted(set(i["order_ids"]))) for i in draft["items"]
        )
        text = draft["message"]
        expected = expected_items(context)
        allowed = {order for _, _, orders in expected for order in orders}
        return bool(
            items == expected and text.strip() and set(ORDER_ID.findall(text)) == allowed
        )
    except (KeyError, TypeError, AttributeError):
        return False


def draft_messages(request, context, orders):
    facts = {"request": request, "context": context, "orders": orders}
    return [
        {"role": "system", "content": f"<policy>\n{POLICY}\n</policy>\n{INSTRUCTIONS}"},
        {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
    ]


def make_draft(completion, model, llm_args, request, context, orders):
    """One request without retries. Returns the parsed draft or None."""
    response = completion(
        model=model,
        messages=draft_messages(request, context, orders),
        tools=[TOOL],
        **llm_args,
    )
    calls = response.choices[0].message.tool_calls or []
    if len(calls) != 1 or calls[0].function.name != "submit_draft":
        return None
    try:
        return json.loads(calls[0].function.arguments)
    except json.JSONDecodeError:
        return None

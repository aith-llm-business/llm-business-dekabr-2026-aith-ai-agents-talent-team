# Чтение заказов в τ-bench Retail

На одну сборку контекста сервер создаёт один [RetailReads](retail.py) с проверенным ID покупателя. Извне доступен только `reads.call(name, arguments)`. Для прямого чтения передаём `RetailTools(db)`, для обмена штатными сообщениями — [RetailToolAdapter](adapter.py).

```python
from store.adapter import RetailToolAdapter
from store.retail import RetailReads

reads = RetailReads(RetailToolAdapter(dispatch), verified_user_id="buyer")
result = reads.call("get_order_details", {"order_id": "#W1"})
```

Сервер передаёт функцию `dispatch(ToolCall) -> ToolMessage`. В [тесте](../tests/test_adapter.py) её роль выполняет `Environment.get_response` с записью вызовов для проверки. При первом обращении по номеру в среду уходят `get_user_details(user_id="buyer")` и, только если заказ есть в списке, `get_order_details(order_id="#W1")`. Результат на вымышленном примере с двумя одинаковыми часами выглядит так.

```json
{
  "outcome": "found",
  "order": {
    "order_id": "#W1",
    "status": "delivered",
    "items": [
      {"item_id": "X", "name": "Watch", "options": {"color": "blue"}, "unit_price_cents": 1234, "quantity": 2}
    ],
    "paid_cents": 2468
  }
}
```

Повторные чтения и `list_my_orders()` используют кеш этой сборки. Чужой и неизвестный номер дают `empty` без чтения деталей. Ошибка среды или несовпадение ID ответа дают `unavailable`. Внутренний `finish_context` обрабатывается за пределами Store. Сам Store блокирует его и любые операции записи.

## Проверка

Из корня репозитория в окружении с [закреплённой версией τ-bench](https://github.com/sierra-research/tau2-bench/tree/d92229001ad574251e4696545abcae1e74c3edaf) выполните

```sh
PYTHON_DOTENV_DISABLED=1 LITELLM_LOCAL_MODEL_COST_MAP=True LOGURU_LEVEL=WARNING \
  .venv/bin/python -m unittest discover -s tests -p 'test_adapter.py' -v
```

Все пять тестов должны пройти без пропусков. Без `tau2` они помечаются как `skipped`. Тесты создают отдельные синтетические `RetailDB`, сравнивают результат двух способов чтения и проверяют вызовы, изоляцию сессий и неизменность базы. Полный оркестратор, агент и LLM в этой проверке не участвуют.

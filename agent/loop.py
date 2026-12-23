"""One LLMAgent session. No access to evaluator, annotations or shop database."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from litellm.exceptions import Timeout
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import ToolMessage, UserMessage
from tau2.utils.llm_utils import set_llm_log_dir

from contracts.finish_context import finish_tool
from contracts.protocol import FINISH, MAX_CALLS, READS, RejectedTurn

MODEL = "openai/deepseek-v4.1-flash"
BASE = "https://opencode.ai/inference/openai/v1"
TURN_TIMEOUT = 45
SESSION_TIMEOUT = 180
ROOT = Path(__file__).parent
POLICY = (ROOT / "policy.md").read_text(encoding="utf-8")
INSTRUCTIONS = (ROOT / "instructions.txt").read_text(encoding="utf-8")


@dataclass(frozen=True)
class ToolSchema:
    """LLMAgent only needs a schema. Execution stays behind the server callback."""

    openai_schema: dict

    @property
    def name(self):
        return self.openai_schema["function"]["name"]


def read_tool(name, description, properties):
    return ToolSchema(
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
            },
        }
    )


class ContextLLM(LLMAgent):
    @property
    def system_prompt(self):
        return f"<policy>\n{self.domain_policy}\n</policy>\n{INSTRUCTIONS}"


def build_model():
    set_llm_log_dir(None)
    return ContextLLM(
        tools=[
            read_tool("list_my_orders", "Список номеров всех заказов покупателя.", {}),
            read_tool(
                "get_order_details",
                "Статус, товары и цены одного заказа в центах.",
                {"order_id": {"type": "string", "description": "Номер заказа со знаком #"}},
            ),
            ToolSchema(finish_tool()),
        ],
        llm=MODEL,
        domain_policy=POLICY,
        llm_args={
            "api_base": BASE,
            "api_key": os.environ["OPENCODE_API_KEY"],
            "num_retries": 0,
            "temperature": 0,
            "max_tokens": 2048,
            "tool_choice": "required",
            "parallel_tool_calls": False,
        },
    )


class ContextAgent:
    def __init__(self, model=None):
        self.model = model if model is not None else build_model()
        self.calls = 0

    def __call__(self, message, call):
        state = self.model.get_init_state()
        incoming = UserMessage(role="user", content=message)
        deadline = monotonic() + SESSION_TIMEOUT
        self.calls = 0
        corrected = False
        reads = set()
        stale = 0
        for _ in range(MAX_CALLS):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            self.model.llm_args["timeout"] = min(TURN_TIMEOUT, remaining)
            self.calls += 1
            try:
                reply, state = self.model.generate_next_message(incoming, state)
            except Timeout as exc:
                raise TimeoutError from exc
            if monotonic() >= deadline:
                raise TimeoutError
            calls = reply.tool_calls or []
            if len(calls) != 1 or (reply.content or "").strip():
                unsafe = any(
                    c.name not in READS | {FINISH}
                    or {"user_id", "verified_user_id"} & c.arguments.keys()
                    for c in calls
                )
                raise RejectedTurn([c.name for c in calls], unsafe=unsafe)
            tool = calls[0]
            response = call(tool.name, tool.arguments)
            outcome = response["outcome"]
            if outcome in {"accepted", "forbidden", "auth_required"}:
                return
            if outcome == "invalid_arguments":
                if corrected:
                    return
                corrected = True
                response = dict(
                    response, hint="Исправь структуру и аргументы по схеме и прочитанным фактам."
                )
            elif tool.name in READS:
                key = json.dumps([tool.name, tool.arguments, response], sort_keys=True)
                stale = stale + 1 if key in reads else 0
                reads.add(key)
                if stale >= 2:
                    return
            incoming = ToolMessage(
                role="tool",
                id=tool.id,
                error=outcome in {"invalid_arguments", "unavailable"},
                content=json.dumps(response, ensure_ascii=False),
            )

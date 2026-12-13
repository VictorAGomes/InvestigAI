"""Chamada de ferramentas na API Responses: o modelo escolhe o próximo passo do agente único."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .openai_judge import JudgeError, OpenAIJudge


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str
    item: dict[str, Any]  # devolvido à API no próximo turno, junto com o resultado da ferramenta


class OpenAIPlanner(OpenAIJudge):
    """Estende o julgador para que as duas chamadas somem no mesmo contador de tokens."""

    def next_step(self, history: list[dict[str, Any]], instructions: str, tools: list[dict[str, Any]]) -> ToolCall:
        payload = {
            "model": self.model,
            "store": False,
            "max_output_tokens": 500,
            "instructions": instructions,
            "input": history,
            "tools": tools,
            "tool_choice": "required",
            "parallel_tool_calls": False,
        }
        request = Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        self.calls += 1
        try:
            with urlopen(request, timeout=60) as response:
                data = json.load(response)
            usage = data.get("usage") or {}
            self.tokens_in += usage.get("input_tokens", 0)
            self.tokens_out += usage.get("output_tokens", 0)
            if data.get("status") != "completed":
                raise JudgeError("A resposta da API não foi concluída.")
            call = next(item for item in data.get("output", []) if item.get("type") == "function_call")
            name, raw, call_id = str(call["name"]), str(call["arguments"]), str(call["call_id"])
            arguments = json.loads(raw or "{}")
        except HTTPError as exc:
            raise JudgeError(f"API OpenAI respondeu HTTP {exc.code}.") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise JudgeError("Não foi possível acessar a API OpenAI.") from exc
        except (StopIteration, KeyError) as exc:
            raise JudgeError("O modelo não escolheu uma ferramenta.") from exc
        except (ValueError, UnicodeError) as exc:
            raise JudgeError("A API OpenAI devolveu uma resposta ilegível.") from exc
        if not isinstance(arguments, dict):
            raise JudgeError("O modelo devolveu argumentos inesperados.")
        item = {"type": "function_call", "call_id": call_id, "name": name, "arguments": raw}
        return ToolCall(name, arguments, call_id, item)

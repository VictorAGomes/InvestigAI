"""Busca na web pela API da Tavily"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .agents.openai_extractor import _local_env


class SearchError(RuntimeError):
    """A busca não pôde ser feita. É diferente de não haver resultados."""


@dataclass(frozen=True, slots=True)
class SearchHit:
    url: str
    title: str
    snippet: str = ""  # resumo dado pela busca; ajuda a escolher a página, nunca serve de evidência


class TavilySearch:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("TAVILY_API_KEY") or _local_env("TAVILY_API_KEY")

    def search(self, query: str, limit: int = 5, domains: tuple[str, ...] = ()) -> list[SearchHit]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        else:
            headers["X-Tavily-Access-Mode"] = "keyless"
        payload = {"query": query[:300], "max_results": limit, "country": "brazil"}
        if domains:
            payload["include_domains"] = list(domains)
        request = Request("https://api.tavily.com/search", method="POST", headers=headers,
                          data=json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        try:
            with urlopen(request, timeout=30) as response:
                data = json.load(response)
            results = data["results"]
        except HTTPError as exc:
            raise SearchError(f"A busca respondeu HTTP {exc.code}.") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise SearchError("Não foi possível acessar a busca.") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise SearchError("A busca devolveu uma resposta ilegível.") from exc
        return [SearchHit(str(item["url"]), str(item.get("title") or ""), str(item.get("content") or ""))
                for item in results
                if isinstance(item, dict) and str(item.get("url", "")).startswith(("http://", "https://"))]

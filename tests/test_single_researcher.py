import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from investigai.__main__ import main
from investigai.agents.openai_judge import JudgeError
from investigai.agents.openai_planner import OpenAIPlanner, ToolCall
from investigai.agents.single_researcher import TOOLS, SingleSourceAgent
from investigai.search import SearchHit
from tests.test_extractor import FakeAgent, record
from tests.test_source_researcher import (BODY, CLAIM, OFFICIAL, PRESS, SOURCE, FakeFetcher, FakeJudge,
                                          FakeSearch, request)


def search(query="ibge levantamento", law=False):
    return "buscar", {"consulta": query, "so_legislacao": law}


def open_page(url):
    return "abrir_pagina", {"url": url}


DONE = ("encerrar", {})


class FakePlanner(FakeJudge):
    """Segue um roteiro de chamadas; quando ele acaba, encerra."""

    def __init__(self, *steps, **judgement):
        super().__init__(**judgement)
        self.steps = list(steps)
        self.histories = []

    def next_step(self, history, instructions, tools):
        self.histories.append(list(history))
        step = self.steps.pop(0) if self.steps else DONE
        if isinstance(step, Exception):
            raise step
        name, arguments = step
        call_id = f"c{len(self.histories)}"
        return ToolCall(name, arguments, call_id,
                        {"type": "function_call", "call_id": call_id, "name": name, "arguments": "{}"})

    def outputs(self):
        return [json.loads(item["output"]) for item in self.histories[-1]
                if item.get("type") == "function_call_output"]


def agent(planner, urls=(), pages=None, error=None, **limits):
    return SingleSourceAgent(FakeSearch(urls, error), FakeFetcher(pages or {}), planner, **limits)


class SingleSourceAgentTests(unittest.TestCase):
    def test_finds_the_document_and_stops_early(self):
        planner = FakePlanner(search(), open_page(OFFICIAL), search("outra"))
        source_agent = agent(planner, [PRESS, OFFICIAL], {PRESS: BODY, OFFICIAL: BODY})
        result = source_agent.research(request())
        self.assertEqual(result.status, "ENCONTRADA")
        self.assertEqual(result.candidates[0].url, OFFICIAL)
        self.assertEqual(len(planner.histories), 2)
        self.assertEqual(len(source_agent.traces[0].queries), 1)

    def test_model_cannot_open_a_url_it_did_not_get_from_the_search(self):
        planner = FakePlanner(open_page(OFFICIAL))
        source_agent = agent(planner, pages={OFFICIAL: BODY})
        result = source_agent.research(request())
        self.assertEqual(result.status, "INCONCLUSIVA")
        self.assertEqual(planner.seen, [])
        self.assertIn("só é possível abrir", planner.outputs()[0]["erro"])

    def test_searching_without_opening_is_never_not_found(self):
        source_agent = agent(FakePlanner(search(), DONE, DONE), [PRESS], {PRESS: BODY})
        result = source_agent.research(request())
        self.assertEqual(result.status, "INCONCLUSIVA")
        self.assertIn("não abriu nenhuma página", result.note)

    def test_results_carry_a_short_summary_for_choosing_pages(self):
        class Summaries(FakeSearch):
            def search(self, query, limit=5, domains=()):
                return [SearchHit(OFFICIAL, "resultado", "x" * 500)]

        planner = FakePlanner(search(), DONE)
        SingleSourceAgent(Summaries(), FakeFetcher({}), planner).research(request())
        self.assertEqual(planner.outputs()[0]["resultados"][0]["resumo"], "x" * 300)

    def test_cannot_give_up_after_a_single_search(self):
        planner = FakePlanner(search("a"), DONE, search("b"), DONE, search("c"), DONE)
        source_agent = agent(planner)
        result = source_agent.research(request())
        self.assertEqual(source_agent.search.queries, ["a", "b", "c"])
        self.assertIn("mais 2 consulta(s)", planner.outputs()[1]["o_que_falta"][0])
        self.assertEqual(result.status, "NAO_ENCONTRADA")

    def test_repeated_give_ups_end_the_research(self):
        planner = FakePlanner()
        agent(planner).research(request())
        self.assertEqual(len(planner.histories), 4)

    def test_review_points_out_unopened_official_pages(self):
        planner = FakePlanner(search(), open_page(PRESS), DONE, open_page(OFFICIAL))
        result = agent(planner, [OFFICIAL, PRESS], {PRESS: BODY, OFFICIAL: BODY}).research(request())
        self.assertEqual(result.status, "ENCONTRADA")
        self.assertEqual(planner.outputs()[-1]["paginas_oficiais_nao_abertas"], [OFFICIAL])

    def test_ignoring_official_pages_twice_is_inconclusive(self):
        planner = FakePlanner(search(), open_page(PRESS), DONE, DONE, source=False, topic=False, excerpt="")
        result = agent(planner, [OFFICIAL, PRESS], {PRESS: BODY, OFFICIAL: BODY}).research(request())
        self.assertEqual(result.status, "INCONCLUSIVA")

    def test_not_found_after_examining_the_results(self):
        planner = FakePlanner(search(), open_page(PRESS), source=False, topic=False, excerpt="")
        result = agent(planner, [PRESS], {PRESS: BODY}).research(request())
        self.assertEqual(result.status, "NAO_ENCONTRADA")

    def test_search_and_page_budgets_are_enforced_in_code(self):
        urls = [f"https://site{n}.example/a" for n in range(4)]
        planner = FakePlanner(search("a"), search("b"), search("c"), *[open_page(u) for u in urls],
                              source=False, topic=False, excerpt="")
        source_agent = agent(planner, urls, {u: BODY for u in urls}, max_searches=2, max_pages=3)
        source_agent.research(request())
        self.assertEqual(source_agent.search.queries, ["a", "b"])
        self.assertEqual(len(planner.seen), 3)
        self.assertEqual(planner.outputs()[2]["erro"], "limite de buscas atingido")
        self.assertEqual(planner.outputs()[-1]["erro"], "limite de páginas atingido")

    def test_turn_limit_stops_the_loop(self):
        planner = FakePlanner(*[search(f"q{n}") for n in range(20)])
        agent(planner, max_turns=3).research(request())
        self.assertEqual(len(planner.histories), 3)

    def test_law_research_starts_with_a_search_on_law_sites(self):
        planner = FakePlanner()
        source_agent = agent(planner, [OFFICIAL])
        source_agent.research(request(source_name="Lei Geral de Proteção de Dados"))
        self.assertIn("planalto.gov.br", source_agent.search.domains[0])
        first = json.loads(planner.histories[0][0]["content"])
        self.assertEqual(first["busca_inicial_em_legislacao"]["resultados"][0]["url"], OFFICIAL)

    def test_the_model_can_restrict_a_search_to_law_sites(self):
        source_agent = agent(FakePlanner(search("norma", law=True)))
        source_agent.research(request())
        self.assertIn("planalto.gov.br", source_agent.search.domains[0])

    def test_cited_url_is_opened_before_asking_the_model(self):
        planner = FakePlanner()
        result = agent(planner, pages={OFFICIAL: BODY}).research(request(cited_url=OFFICIAL))
        self.assertEqual(result.status, "ENCONTRADA")
        self.assertEqual(planner.histories, [])

    def test_anonymous_and_vague_sources_do_not_call_the_model(self):
        for changes in ({"source_type": "anonima"}, {"source_name": "um estudo"}):
            planner = FakePlanner(search())
            self.assertEqual(agent(planner).research(request(**changes)).status, "INCONCLUSIVA")
            self.assertEqual(planner.histories, [])

    def test_planner_failure_keeps_what_was_found_and_is_inconclusive(self):
        planner = FakePlanner(search(), open_page(PRESS), JudgeError("API OpenAI respondeu HTTP 500."))
        result = agent(planner, [PRESS], {PRESS: BODY}).research(request())
        self.assertEqual(result.status, "INCONCLUSIVA")
        self.assertEqual(result.candidates[0].url, PRESS)
        self.assertIn("500", result.note)

    def test_search_failure_is_inconclusive(self):
        result = agent(FakePlanner(search()), error="A busca respondeu HTTP 432.").research(request())
        self.assertEqual(result.status, "INCONCLUSIVA")

    def test_cli_selects_the_single_agent(self):
        text = f"Segundo o {SOURCE}, {CLAIM}."
        extractor = FakeAgent([record(SOURCE, "documento", text, CLAIM)])
        single = agent(FakePlanner(search(), open_page(OFFICIAL)), [OFFICIAL], {OFFICIAL: BODY})
        output = io.StringIO()
        with patch("investigai.pipeline.extract", wraps=lambda t, agent=None: __import__(
                "investigai.extractor", fromlist=["extract"]).extract(t, extractor)), \
                patch("investigai.__main__.SingleSourceAgent", return_value=single), \
                patch("sys.stdin", io.StringIO(text)), redirect_stdout(output):
            code = main(["--buscar-fontes", "--arquitetura", "unico", "--no-save"])
        self.assertEqual(code, 0)
        attribution = json.loads(output.getvalue())["fontes"][0]["atribuicoes"][0]
        self.assertEqual(attribution["pesquisa_fonte"]["status"], "ENCONTRADA")


class PlannerApiTests(unittest.TestCase):
    def call(self, output):
        response = {"status": "completed", "usage": {"input_tokens": 7, "output_tokens": 2}, "output": output}

        def fake_urlopen(req, timeout):
            body = json.loads(req.data)
            self.assertFalse(body["store"])
            self.assertEqual(body["tool_choice"], "required")
            self.assertFalse(body["parallel_tool_calls"])
            self.assertTrue(all(tool["strict"] for tool in body["tools"]))
            return io.BytesIO(json.dumps(response).encode())

        planner = OpenAIPlanner(api_key="test-key", model="gpt-4o-mini")
        with patch("investigai.agents.openai_planner.urlopen", side_effect=fake_urlopen):
            return planner, planner.next_step([{"role": "user", "content": "x"}], "instruções", TOOLS)

    def test_reads_the_tool_call_and_counts_tokens(self):
        planner, call = self.call([{"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "abrir_pagina",
                                    "arguments": json.dumps({"url": OFFICIAL})}])
        self.assertEqual((call.name, call.arguments, call.call_id), ("abrir_pagina", {"url": OFFICIAL}, "c1"))
        self.assertNotIn("id", call.item)
        self.assertEqual((planner.calls, planner.tokens_in, planner.tokens_out), (1, 7, 2))

    def test_answer_without_a_tool_is_an_error(self):
        with self.assertRaises(JudgeError):
            self.call([{"type": "message", "content": []}])


if __name__ == "__main__":
    unittest.main()

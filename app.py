"""Interface web do InvestigAI com uma página para cada arquitetura de pesquisa de fontes.

As três páginas usam o mesmo fluxo de `investigai.process_news`
e os mesmos componentes de tela, o que muda é só o agente de fontes e o rastro que cada um deixa.
O resultado de cada arquitetura fica na sessão, e a página "Comparação" os põe lado a lado.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, time
from typing import Any, Callable
from urllib.parse import urlsplit

import streamlit as st

from investigai import ClaimVerifier, MultiSourceAgent, SingleSourceAgent, SourceAgent, process_news
from investigai.agents.single_researcher import MAX_SEARCHES, MAX_TURNS, MIN_SEARCHES
from investigai.agents.source_researcher import MAX_ATTEMPTS, MAX_PAGES, ResearchTrace
from investigai.database import DEFAULT_DB, list_sources
from investigai.extractor import MAX_TEXT_LENGTH

EXEMPLO = Path(__file__).parent / "examples" / "noticia_demo.txt"

STATUS: dict[str, tuple[str, str]] = {
    "ENCONTRADA": ("green", "Página oficial da fonte localizada."),
    "INCONCLUSIVA": ("orange", "Há dúvida sobre qual é o documento original."),
    "NAO_ENCONTRADA": ("gray", "Nenhuma página se identificou como a fonte citada."),
    "PENDENTE": ("blue", "A busca de fontes não foi executada."),
}
VEREDITOS: dict[str, str] = {
    "SUSTENTADA": "green", "DISTORCIDA": "orange", "CONTRADITA": "red", "NAO_VERIFICAVEL": "gray",
}
ROTULOS = {
    "ENCONTRADA": "Encontradas", "INCONCLUSIVA": "Inconclusivas", "NAO_ENCONTRADA": "Não encontradas",
    "PENDENTE": "Pendentes", "SUSTENTADA": "Sustentadas", "DISTORCIDA": "Distorcidas",
    "CONTRADITA": "Contraditas", "NAO_VERIFICAVEL": "Não verificáveis",
}

AVISO = (
    "Esta etapa só identifica quem disse o quê e onde está o documento citado. "
    "Nenhuma afirmação foi comparada com a fonte, então não há conclusão sobre ser verdadeira ou falsa."
)
AVISO_VEREDITO = "Os vereditos são propostas automáticas e precisam de revisão humana."


@dataclass(frozen=True)
class Arquitetura:
    chave: str
    titulo: str
    fabrica: Callable[[], SourceAgent]
    resumo: str
    passos: tuple[str, ...]


ARQUITETURAS = (
    Arquitetura(
        "workflow", "Workflow", SourceAgent,
        "A ordem dos passos é fixa e decidida pelo código. O modelo só entra para julgar se cada página "
        "é o documento da fonte.",
        (
            "Abre o link citado na notícia, se houver.",
            "Busca na web com consultas montadas pelo código. Para leis, começa pelos sites de legislação.",
            "Lê cada página e pergunta ao modelo se ela é o documento original e se trata do assunto.",
            "Se nada servir, o modelo reescreve a consulta e o código tenta mais uma vez.",
            f"Limites por afirmação: {MAX_PAGES} páginas lidas e {MAX_ATTEMPTS} tentativas.",
        ),
    ),
    Arquitetura(
        "unico", "Agente único", SingleSourceAgent,
        "Um único agente decide a cada turno a próxima ação. O código limita o que ele pode fazer e confere "
        "o resultado.",
        (
            "A cada turno o modelo escolhe entre buscar, abrir uma página ou encerrar.",
            "Só abre endereços que vieram da busca ou da notícia.",
            "Para leis, a primeira busca é feita pelo código, restrita aos sites de legislação.",
            f"Sem achado, só pode encerrar depois de {MIN_SEARCHES} consultas diferentes.",
            "Se encerrar sem examinar os resultados da busca, o status vira INCONCLUSIVA.",
            f"Limites por afirmação: {MAX_SEARCHES} buscas, {MAX_PAGES} páginas lidas, "
            f"{MAX_ATTEMPTS} tentativas e {MAX_TURNS} turnos.",
        ),
    ),
    Arquitetura(
        "multiagente", "Multiagente", MultiSourceAgent,
        "Dois pesquisadores independentes propõem consultas, um coordenador reúne os resultados e um revisor "
        "julga as páginas.",
        (
            "Um pesquisador busca a publicação da instituição, o outro busca o documento citado por título, "
            "ano ou número.",
            "Cada um propõe uma consulta com o modelo e usa a busca web. A falha de um não impede o outro.",
            "O coordenador reúne as URLs e prioriza as oficiais e as encontradas pelos dois.",
            "O revisor avalia as páginas com o mesmo julgamento e as mesmas regras de status do workflow.",
            "Se o link citado não resolve o caso, faz ao menos duas chamadas ao modelo só para planejar as buscas.",
        ),
    ),
)
NOTA_COMUM = (
    "As três arquiteturas usam a mesma leitura de página, o mesmo julgamento e a mesma decisão de status. "
    "A diferença está em quem decide os passos da pesquisa."
)

_MARKDOWN_ESPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|~<>$:&])")


def _md(texto: str) -> str:
    """Escapa texto vindo da notícia ou da web para que não seja interpretado como Markdown."""
    return _MARKDOWN_ESPECIAL.sub(r"\\\1", str(texto))


def _link(titulo: str, url: str) -> str:
    seguro = url.replace("(", "%28").replace(")", "%29").replace(" ", "%20")
    return f"[{_md(titulo)}]({seguro})"


def _numero(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


@dataclass(frozen=True)
class Opcoes:
    verificar: bool
    salvar: bool
    db_path: str

def analisar(arq: Arquitetura, texto: str, opcoes: Opcoes) -> dict[str, Any] | None:
    try:
        agente = arq.fabrica() 
        verificador = ClaimVerifier() if opcoes.verificar else None
        inicio = perf_counter()
        resultado = process_news(texto, source_agent=agente, verifier=verificador,
                                 db_path=opcoes.db_path, persist=opcoes.salvar)
        segundos = round(perf_counter() - inicio, 1)
    except (OSError, ValueError) as exc: 
        st.error(f"Não foi possível concluir a análise: {exc}")
        return None
    return {
        "arquitetura": arq.chave,
        "texto": texto,
        "resultado": resultado,
        "rastros": {rastro.attribution_id: rastro for rastro in agente.traces},
        "segundos": segundos,
        "momento": time(),
    }


def atribuicoes(resultado: dict[str, Any]):
    for fonte in resultado["fontes"]:
        yield from ((fonte, item) for item in fonte["atribuicoes"])


def calcular_metricas(analise: dict[str, Any]) -> dict[str, float]:
    """Somas dos rastros da pesquisa de fontes. Não incluem a extração nem a verificação."""
    rastros = list(analise["rastros"].values())
    return {
        "Tempo total (s)": analise["segundos"],
        "Chamadas ao modelo": sum(r.llm_calls for r in rastros),
        "Tokens de entrada": sum(r.tokens_in for r in rastros),
        "Tokens de saída": sum(r.tokens_out for r in rastros),
        "Consultas": sum(len(r.queries) for r in rastros),
        "Páginas consultadas": sum(len(r.findings) for r in rastros),
    }


def mostrar_metricas(analise: dict[str, Any]) -> None:
    valores = list(calcular_metricas(analise).items())
    for inicio in range(0, len(valores), 3):
        for coluna, (nome, valor) in zip(st.columns(3), valores[inicio:inicio + 3]):
            coluna.metric(nome, f"{valor:.0f} s" if nome.endswith("(s)") else _numero(valor))
    st.caption("Chamadas, tokens, consultas e páginas contam só a pesquisa de fontes. "
               "O tempo total inclui a extração e, se ligada, a verificação.")


def mostrar_resumo(resultado: dict[str, Any]) -> None:
    itens = [item for _, item in atribuicoes(resultado)]
    status = Counter(item["pesquisa_fonte"]["status"] for item in itens)
    colunas = st.columns(1 + len(STATUS))
    colunas[0].metric("Afirmações", len(itens))
    for coluna, chave in zip(colunas[1:], STATUS):
        coluna.metric(ROTULOS[chave], status.get(chave, 0))
    vereditos = Counter(item["verificacao"]["veredito"] for item in itens if item.get("verificacao"))
    if vereditos:
        for coluna, chave in zip(st.columns(len(VEREDITOS)), VEREDITOS):
            coluna.metric(ROTULOS[chave], vereditos.get(chave, 0))


def mostrar_rastro(rastro: ResearchTrace | None) -> None:
    if rastro is None:
        return
    with st.expander("Rastro da pesquisa"):
        st.caption(f"{rastro.seconds:.1f} s | {rastro.llm_calls} chamadas ao modelo | "
                   f"{_numero(rastro.tokens_in)} tokens de entrada | {_numero(rastro.tokens_out)} de saída")
        if rastro.agent_steps:
            st.markdown("**Passos por papel**")
            st.dataframe(
                [{"Agente": str(passo.get("agente", "")), "Consulta": str(passo.get("consulta", "")),
                  "Endereço": str(passo.get("url", "")),
                  "Resultado": str(passo.get("resultado", passo.get("resultados", "")))}
                 for passo in rastro.agent_steps],
                hide_index=True,
            )
        elif rastro.queries:
            st.markdown("**Consultas feitas**")
            for consulta in rastro.queries:
                st.markdown(f"- {_md(consulta)}")
        if rastro.findings:
            st.markdown("**Páginas examinadas**")
            sim_nao = lambda valor: "Sim" if valor else "Não"
            st.dataframe(
                [{"Página": f.url, "Oficial": sim_nao(f.official), "Lida": sim_nao(f.read),
                  "É o documento": sim_nao(f.original), "Trata do assunto": sim_nao(f.on_topic),
                  "Erro": f.error or ""} for f in rastro.findings],
                hide_index=True,
            )
        if rastro.failures:
            st.caption("Falhas: " + "; ".join(_md(falha) for falha in rastro.failures))
        if not (rastro.queries or rastro.findings or rastro.failures):
            st.caption("Nenhuma busca foi feita para esta afirmação.")


def mostrar_atribuicao(item: dict[str, Any], rastro: ResearchTrace | None) -> None:
    pesquisa = item["pesquisa_fonte"]
    cor, significado = STATUS[pesquisa["status"]]
    with st.container(border=True):
        st.markdown(f"**Afirmação:** {_md(item['afirmacao'])}")
        st.caption(f"Trecho da notícia: {_md(item['trecho'])}")
        st.markdown(f":{cor}[**{pesquisa['status']}**] {significado}")
        if pesquisa["observacao"]:
            st.caption(_md(pesquisa["observacao"]))
        for ref in pesquisa["referencias"]:
            st.markdown(f"- {_link(ref['title'], ref['url'])} ({_md(urlsplit(ref['url']).netloc)})")
            if ref.get("excerpt"):
                st.caption(f"Trecho encontrado na página: {_md(ref['excerpt'])}")
        verificacao = item.get("verificacao")
        if verificacao:
            st.markdown(f"**Veredito proposto:** :{VEREDITOS.get(verificacao['veredito'], 'gray')}"
                        f"[**{_md(verificacao['veredito'])}**]")
            if verificacao["observacao"]:
                st.write(_md(verificacao["observacao"]))
            if verificacao["url"]:
                st.markdown(f"**Evidência:** {_link('Documento consultado', verificacao['url'])}")
            if verificacao["trecho"]:
                st.caption(f"Trecho do documento: {_md(verificacao['trecho'])}")
            if verificacao["diferencas"]:
                st.caption("Diferenças: " + ", ".join(map(_md, verificacao["diferencas"])))
        mostrar_rastro(rastro)


def mostrar_analise(analise: dict[str, Any]) -> None:
    resultado = analise["resultado"]
    if not resultado["fontes"]:
        st.info("Nenhuma afirmação atribuída a uma fonte explícita foi encontrada neste texto.")
        return
    tem_veredito = any(item.get("verificacao") for _, item in atribuicoes(resultado))
    st.caption(AVISO_VEREDITO if tem_veredito else AVISO)
    mostrar_resumo(resultado)
    st.subheader("Custo da pesquisa", divider="gray")
    mostrar_metricas(analise)
    for fonte in resultado["fontes"]:
        st.subheader(fonte["nome"], divider="gray")
        detalhes = f"Tipo: {fonte['tipo']}"
        if fonte["url_citada"]:
            detalhes += f" | Link citado na notícia: {_link(fonte['url_citada'], fonte['url_citada'])}"
        st.caption(detalhes)
        for item in fonte["atribuicoes"]:
            mostrar_atribuicao(item, analise["rastros"].get(item["id"]))
    with st.expander("Dados completos (JSON)"):
        bruto = json.dumps(resultado, ensure_ascii=False, indent=2)
        st.download_button("Baixar JSON", bruto, file_name=f"investigai_{analise['arquitetura']}.json",
                           mime="application/json")
        st.code(bruto, language="json")


def mostrar_base(db_path: str) -> None:
    if not Path(db_path).exists():
        st.info("A base ainda não existe. Ela é criada na primeira análise salva.")
        return
    try:
        fontes = list_sources(db_path)
    except Exception as exc:  # arquivo que não é uma base SQLite válida, por exemplo
        st.error(f"Não foi possível ler a base: {exc}")
        return
    if not fontes:
        st.info("A base não tem fontes salvas.")
        return
    st.dataframe(
        [{"Fonte": f["nome"], "Tipo": f["tipo"], "Link citado": f["url_citada"],
          "Link verificado": f["url_verificada"], "Afirmações": f["total_atribuicoes"]} for f in fontes],
        hide_index=True,
    )


def carregar_exemplo() -> None:
    st.session_state["noticia"] = EXEMPLO.read_text(encoding="utf-8")


def _guardar_noticia(chave: str) -> None:
    st.session_state["noticia"] = st.session_state[chave]


def campo_noticia(chave_pagina: str) -> str:
    chave = f"texto_{chave_pagina}"
    st.session_state[chave] = st.session_state.get("noticia", "")
    return st.text_area("Texto da notícia", key=chave, height=240, max_chars=MAX_TEXT_LENGTH,
                        placeholder="Cole aqui o texto completo da notícia.",
                        on_change=_guardar_noticia, args=(chave,))


def montar_pagina(arq: Arquitetura, opcoes: Opcoes) -> Callable[[], None]:
    def pagina() -> None:
        st.title(arq.titulo)
        st.write(arq.resumo)
        with st.expander("Como esta arquitetura funciona"):
            for passo in arq.passos:
                st.markdown(f"- {passo}")
            st.caption(NOTA_COMUM)

        texto = campo_noticia(arq.chave)
        col_analisar, col_exemplo = st.columns(2)
        executar = col_analisar.button("Analisar notícia", type="primary", key=f"analisar_{arq.chave}",
                                       disabled=not texto.strip())
        col_exemplo.button("Usar notícia de exemplo", key=f"exemplo_{arq.chave}", on_click=carregar_exemplo)

        analises = st.session_state.setdefault("analises", {})
        if executar:
            with st.spinner(f"Pesquisando fontes com a arquitetura {arq.titulo.lower()}. "
                            "Pode levar alguns minutos."):
                analise = analisar(arq, texto, opcoes)
            if analise is not None:
                analises[arq.chave] = analise

        analise = analises.get(arq.chave)
        if analise is not None:
            if analise["texto"].strip() != texto.strip():
                st.warning("O resultado abaixo é de outra notícia, diferente da que está no campo.")
            mostrar_analise(analise)

    pagina.__name__ = f"pagina_{arq.chave}"
    return pagina


def pagina_comparacao() -> None:
    st.title("Comparação")
    st.write("Os resultados de cada arquitetura para a mesma notícia, lado a lado.")
    analises = st.session_state.get("analises", {})
    titulos = {arq.chave: arq.titulo for arq in ARQUITETURAS}
    if not analises:
        st.info("Analise uma notícia em pelo menos duas arquiteturas para comparar.")
        return

    referencia = max(analises.values(), key=lambda a: a["momento"])
    validas = {chave: a for chave, a in analises.items() if a["texto"].strip() == referencia["texto"].strip()}
    excluidas = [titulos[chave] for chave in analises if chave not in validas]
    if excluidas:
        st.warning("Ficaram de fora, por terem analisado outra notícia: " + ", ".join(excluidas) + ". "
                   "A comparação usa a notícia da análise mais recente.")
    if len(validas) < 2:
        st.info("Falta analisar esta mesma notícia em outra arquitetura.")
        return

    st.subheader("Custo da pesquisa", divider="gray")
    st.dataframe(
        [{"Arquitetura": titulos[chave], **calcular_metricas(a)} for chave, a in validas.items()],
        hide_index=True,
    )
    st.caption("Tokens, chamadas, consultas e páginas contam só a pesquisa de fontes.")

    st.subheader("Status por afirmação", divider="gray")
    linhas: dict[str, dict[str, str]] = {}
    for chave, analise in validas.items():
        for fonte, item in atribuicoes(analise["resultado"]):
            linha = linhas.setdefault(item["id"], {"Fonte": fonte["nome"], "Afirmação": item["afirmacao"]})
            linha[titulos[chave]] = item["pesquisa_fonte"]["status"]
            if item.get("verificacao"):
                linha[f"{titulos[chave]} (veredito)"] = item["verificacao"]["veredito"]
    colunas = ["Fonte", "Afirmação"] + [titulos[chave] for chave in validas]
    if any(item.get("verificacao") for a in validas.values() for _, item in atribuicoes(a["resultado"])):
        colunas += [f"{titulos[chave]} (veredito)" for chave in validas]
    tabela = []
    for linha in linhas.values():
        linha = {coluna: linha.get(coluna, "") for coluna in colunas}
        status = {linha[titulos[chave]] for chave in validas}
        linha["Status iguais"] = "Sim" if len(status) == 1 else "Não"
        tabela.append(linha)
    st.dataframe(tabela, hide_index=True)
    st.caption("Uma rodada de cada arquitetura é só uma amostra: o resultado varia entre rodadas. "
               "Para medir de verdade, use `python -m evals.run_sources --arch all --repeat 3`.")


def pagina_base(opcoes: Opcoes) -> Callable[[], None]:
    def pagina() -> None:
        st.title("Base de dados")
        st.write("Fontes salvas em SQLite. A base guarda uma pesquisa por afirmação e não registra a "
                 "arquitetura: se a mesma notícia for salva por duas arquiteturas, a última substitui a anterior.")
        mostrar_base(opcoes.db_path)

    pagina.__name__ = "pagina_base"
    return pagina


def main() -> None:
    st.set_page_config(page_title="InvestigAI", layout="centered")

    with st.sidebar:
        st.header("Opções")
        verificar = st.checkbox("Comparar afirmações com as fontes", value=False,
                                help="Depois de achar a fonte, propõe um veredito para cada afirmação. "
                                     "Faz mais chamadas ao modelo.")
        salvar = st.checkbox("Salvar na base SQLite", value=False,
                             help="Desligado por padrão: a base guarda uma pesquisa por afirmação, então "
                                  "rodar a mesma notícia em várias arquiteturas sobrescreveria os resultados.")
        db_path = st.text_input("Arquivo da base", value=str(DEFAULT_DB), disabled=not salvar)
        st.caption("A notícia, o nome da fonte e a afirmação são enviados à OpenAI e à Tavily.")
    opcoes = Opcoes(verificar, salvar, db_path)

    paginas = {
        "Arquiteturas": [
            st.Page(montar_pagina(arq, opcoes), title=arq.titulo,
                    url_path=None if i == 0 else arq.chave,  # a página padrão fica na raiz da URL
                    default=i == 0)
            for i, arq in enumerate(ARQUITETURAS)
        ],
        "Resultados": [
            st.Page(pagina_comparacao, title="Comparação", url_path="comparacao"),
            st.Page(pagina_base(opcoes), title="Base de dados", url_path="base"),
        ],
    }
    st.navigation(paginas).run()


if __name__ == "__main__":
    main()
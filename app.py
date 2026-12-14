from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import streamlit as st

from investigai import ClaimVerifier, MultiSourceAgent, SingleSourceAgent, SourceAgent, process_news
from investigai.database import DEFAULT_DB, list_sources
from investigai.extractor import MAX_TEXT_LENGTH

EXEMPLO = Path(__file__).parent / "examples" / "noticia_demo.txt"

STATUS: dict[str, tuple[str, str]] = {
    "ENCONTRADA": ("green", "Página oficial da fonte localizada."),
    "INCONCLUSIVA": ("orange", "Há dúvida sobre qual é o documento original."),
    "NAO_ENCONTRADA": ("gray", "Nenhuma página se identificou como a fonte citada."),
    "PENDENTE": ("blue", "A busca de fontes não foi executada."),
}

ROTULOS = {"ENCONTRADA": "Encontradas", "INCONCLUSIVA": "Inconclusivas",
           "NAO_ENCONTRADA": "Não encontradas", "PENDENTE": "Pendentes"}

AVISO = (
    "Esta etapa só identifica quem disse o quê e onde está o documento citado. "
    "Nenhuma afirmação foi comparada com a fonte, então não há conclusão sobre ser verdadeira ou falsa."
)

_MARKDOWN_ESPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|~<>$:&])")


def _md(texto: str) -> str:
    """Escapa texto vindo da notícia ou da web para que não seja interpretado como Markdown."""
    return _MARKDOWN_ESPECIAL.sub(r"\\\1", texto)


def _link(titulo: str, url: str) -> str:
    seguro = url.replace("(", "%28").replace(")", "%29").replace(" ", "%20")
    return f"[{_md(titulo)}]({seguro})"


def carregar_exemplo() -> None:
    st.session_state["texto"] = EXEMPLO.read_text(encoding="utf-8")


def analisar(texto: str, buscar_fontes: bool, verificar: bool, arquitetura: str,
            salvar: bool, db_path: str) -> dict[str, Any] | None:
    """Executa o mesmo fluxo de `python -m investigai`; devolve None se houver erro."""
    try:
        agents = {"workflow": SourceAgent, "unico": SingleSourceAgent,
                  "multiagente": MultiSourceAgent}
        agente = agents[arquitetura]() if buscar_fontes else None
        return process_news(texto, source_agent=agente,
                            verifier=ClaimVerifier() if verificar else None,
                            db_path=db_path, persist=salvar)
    except (OSError, ValueError) as exc:
        st.error(f"Não foi possível concluir a análise: {exc}")
        return None


def atribuicoes(resultado: dict[str, Any]):
    for fonte in resultado["fontes"]:
        yield from ((fonte, item) for item in fonte["atribuicoes"])


def mostrar_resumo(resultado: dict[str, Any]) -> None:
    itens = [item for _, item in atribuicoes(resultado)]
    contagem = Counter(item["pesquisa_fonte"]["status"] for item in itens)
    colunas = st.columns(1 + len(STATUS))
    colunas[0].metric("Afirmações", len(itens))
    for coluna, status in zip(colunas[1:], STATUS):
        coluna.metric(ROTULOS[status], contagem.get(status, 0))


def mostrar_atribuicao(item: dict[str, Any]) -> None:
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
            st.markdown(f"**Veredito proposto:** {_md(verificacao['veredito'])}")
            if verificacao["observacao"]:
                st.write(_md(verificacao["observacao"]))
            if verificacao["url"]:
                st.markdown(f"**Evidência:** {_link('Documento consultado', verificacao['url'])}")
            if verificacao["trecho"]:
                st.caption(f"Trecho do documento: {_md(verificacao['trecho'])}")
            if verificacao["diferencas"]:
                st.caption("Diferenças: " + ", ".join(map(_md, verificacao["diferencas"])))


def mostrar_resultado(resultado: dict[str, Any]) -> None:
    if not resultado["fontes"]:
        st.info("Nenhuma afirmação atribuída a uma fonte explícita foi encontrada neste texto.")
        return
    if any(item.get("verificacao") for _, item in atribuicoes(resultado)):
        st.caption("Os vereditos são propostas automáticas e precisam de revisão humana.")
    else:
        st.caption(AVISO)
    mostrar_resumo(resultado)
    for fonte in resultado["fontes"]:
        st.subheader(fonte["nome"], divider="gray")
        detalhes = f"Tipo: {fonte['tipo']}"
        if fonte["url_citada"]:
            detalhes += f" | Link citado na notícia: {_link(fonte['url_citada'], fonte['url_citada'])}"
        st.caption(detalhes)
        for item in fonte["atribuicoes"]:
            mostrar_atribuicao(item)
    with st.expander("Dados completos (JSON)"):
        bruto = json.dumps(resultado, ensure_ascii=False, indent=2)
        st.download_button("Baixar JSON", bruto, file_name="investigai.json", mime="application/json")
        st.code(bruto, language="json")


def mostrar_base(db_path: str) -> None:
    if not Path(db_path).exists():
        st.info("A base ainda não existe. Ela é criada na primeira análise salva.")
        return
    try:
        fontes = list_sources(db_path)
    except Exception as exc:
        st.error(f"Não foi possível ler a base: {exc}")
        return
    if not fontes:
        st.info("A base não tem fontes salvas.")
        return
    st.dataframe(
        [{"Fonte": f["nome"], "Tipo": f["tipo"], "Link citado": f["url_citada"],
          "Afirmações": f["total_atribuicoes"]} for f in fontes],
        hide_index=True, use_container_width=True,
    )


def main() -> None:
    st.set_page_config(page_title="InvestigAI", layout="centered")
    st.title("InvestigAI")
    st.write("Cole uma notícia para identificar as afirmações atribuídas a fontes "
             "e localizar o documento original de cada uma.")

    with st.sidebar:
        st.header("Opções")
        buscar_fontes = st.checkbox("Buscar fontes originais na web", value=True,
                                    help="Mais lento: abre páginas e consulta a OpenAI e a Tavily "
                                         "para cada afirmação. Sem isso, só extrai as afirmações.")
        arquitetura = st.selectbox("Arquitetura da pesquisa", ["workflow", "unico", "multiagente"],
                                    disabled=not buscar_fontes)
        verificar = st.checkbox("Comparar afirmações com as fontes", disabled=not buscar_fontes)
        salvar = st.checkbox("Salvar na base SQLite", value=True)
        db_path = st.text_input("Arquivo da base", value=str(DEFAULT_DB), disabled=not salvar)
        st.caption("A notícia, o nome da fonte e a afirmação são enviados à OpenAI e, "
                   "com a busca ligada, à Tavily.")

    aba_analise, aba_base = st.tabs(["Análise", "Base de dados"])

    with aba_analise:
        texto = st.text_area("Texto da notícia", key="texto", height=240, max_chars=MAX_TEXT_LENGTH,
                             placeholder="Cole aqui o texto completo da notícia.")
        col_analisar, col_exemplo = st.columns([1, 1])
        executar = col_analisar.button("Analisar notícia", type="primary", disabled=not texto.strip())
        col_exemplo.button("Usar notícia de exemplo", on_click=carregar_exemplo)

        if executar:
            with st.spinner("Analisando. Com a busca de fontes ligada, pode levar alguns minutos."):
                st.session_state["resultado"] = analisar(
                    texto, buscar_fontes, buscar_fontes and verificar, arquitetura, salvar, db_path,
                )

        if st.session_state.get("resultado"):
            mostrar_resultado(st.session_state["resultado"])

    with aba_base:
        mostrar_base(db_path)


if __name__ == "__main__":
    main()

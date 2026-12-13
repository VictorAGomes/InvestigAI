# Integração do agente de fontes

O extrator isolado é `extract_claims(texto)` em `investigai/extractor.py`: recebe a notícia completa e devolve `{"documento_id": ..., "afirmacoes": [...]}` sem pesquisar fontes. O ponto de entrada para encadear agentes é `process_news` em `investigai/pipeline.py`. Ele extrai as atribuições, salva a base e chama `source_agent.research(request)` uma vez para cada relação **fonte → afirmação**. O agente de fontes não precisa conhecer SQLite nem a API OpenAI usada pelo extrator.

## Contrato do extrator

`ExtractionAgent.extract(text: str) -> ExtractionBatch` é o contrato interno em `investigai/contracts.py`. O lote contém objetos `ExtractedAttribution` com `source_name`, `source_type`, `cited_url`, `claim` e `quote`. `OpenAIAgent` converte o JSON estruturado do modelo para esse tipo. Depois, `extract_claims` confere os trechos literais e produz o JSON público. Assim, um extrator de outro provedor pode implementar o mesmo protocolo sem alterar o pipeline.

## Contrato de entrada

`SourceResearchRequest` em `investigai/contracts.py` contém:

| Campo | Conteúdo |
|---|---|
| `document_id` | ID estável da notícia |
| `attribution_id` | ID estável da relação fonte → afirmação |
| `source_id`, `source_name`, `source_type` | Identificação da fonte citada |
| `cited_url` | URL presente na notícia, ou `None` |
| `claim` | Afirmação factual literal, contida em `quote` |
| `quote` | Trecho literal que mostra a atribuição |
| `article_text` | Texto completo da notícia, para contexto |

`article_text` e `cited_url` vêm da notícia e devem ser tratados como dados não confiáveis. Se o agente abrir URLs, precisa restringir esquemas e endereços internos antes da requisição.

## Contrato de saída

O método devolve `SourceResearchResult` com o **mesmo `attribution_id`**:

| `status` | Significado |
|---|---|
| `ENCONTRADA` | Ao menos uma referência candidata foi encontrada; exige `candidates` não vazio |
| `NAO_ENCONTRADA` | Nenhuma referência foi encontrada; exige `candidates` vazio |
| `INCONCLUSIVA` | Há dúvida sobre a identificação da fonte; pode conter candidatos |

Cada `SourceCandidate` contém `url` HTTP(S), `title` e `excerpt` opcional. `note` é uma observação curta. Esses dados não são vereditos sobre a afirmação. `PENDENTE` é usado somente pelo pipeline quando nenhum agente de fontes foi conectado.

## Exemplo de conexão

```python
from investigai import process_news
from investigai.contracts import (
    SourceCandidate,
    SourceResearchRequest,
    SourceResearchResult,
)


class MeuAgenteDeFontes:
    def research(self, request: SourceResearchRequest) -> SourceResearchResult:
        # Implemente aqui a busca e a identificação da fonte original.
        # O exemplo representa uma busca que não encontrou uma referência.
        return SourceResearchResult(
            attribution_id=request.attribution_id,
            status="NAO_ENCONTRADA",
            note="Nenhuma fonte original identificada nesta busca.",
        )


resultado = process_news(
    "Segundo o levantamento de 2024 do IBGE, 20% da população é pobre.",
    source_agent=MeuAgenteDeFontes(),
)
```

Quando houver uma referência original, retorne, por exemplo:

```python
SourceResearchResult(
    attribution_id=request.attribution_id,
    status="ENCONTRADA",
    candidates=(
        SourceCandidate(
            url="https://exemplo.gov.br/documento",
            title="Título do documento",
            excerpt="Trecho localizado no documento",
        ),
    ),
)
```

O teste [test_pipeline.py](../tests/test_pipeline.py) traz um agente simulado executável. Para testar sem chave de API, passe também um `extraction_agent` simulado e `persist=False`.

## Persistência e falhas

Com `persist=True`, a extração é salva antes da pesquisa. Cada retorno do agente de fontes atualiza `source_research` e substitui seus candidatos em `source_candidates`, sem duplicar registros ao reprocessar a notícia. Outra etapa pode ler o resultado por `load_source_research(attribution_id, db_path)`. Se o agente lançar uma exceção ou devolver outro ID, a execução para; atribuições já extraídas podem permanecer salvas. Com `persist=False`, nenhuma base é criada.

Uma etapa futura de verificação poderá consumir `attribution_id`, `claim` e as referências candidatas. Ela deverá consultar a fonte original e produzir evidência própria antes de declarar um veredito.

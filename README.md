# InvestigAI

InvestigAI é um projeto acadêmico para apoiar a checagem de afirmações em notícias. A proposta é receber uma notícia em texto, identificar afirmações factuais que possam ser verificadas, localizar as fontes originais e comparar cada afirmação com as evidências encontradas. O resultado final deverá mostrar uma conclusão justificada, os links consultados e eventuais ressalvas para revisão humana.

O projeto cobre afirmações com ou sem números e fontes de diferentes tipos, como levantamentos, estudos, documentos públicos, páginas institucionais e declarações verificáveis. O exemplo do IBGE abaixo ilustra o fluxo; o sistema não se limita ao IBGE.

## Fluxo do projeto

| Etapa | Responsabilidade | Estado |
|---|---|---|
| Extrator | Separa afirmações checáveis e registra a fonte e o trecho exatos da notícia. | Implementado |
| Agente de fontes | Procura o documento ou página original associado a cada afirmação. | Contrato e integração preparados; busca real pendente |
| Verificador | Compara a afirmação com a fonte original, considera período e contexto e registra as evidências. | Planejado |
| Apresentação | Mostra conclusão, justificativa e fontes para revisão antes de compartilhar o resultado. | Planejada |

A presença de uma fonte citada na notícia não confirma a afirmação. Um veredito só fará sentido depois que o verificador consultar a fonte original. As categorias de veredito e os critérios de decisão serão definidos e avaliados pelo grupo antes de usar o fluxo completo.

## O que funciona hoje

O extrator recebe o texto completo e devolve JSON com a fonte mais específica citada, a afirmação literal e o trecho que liga as duas. No exemplo sintético:

```text
Segundo o levantamento de 2024 do IBGE, 20% da população é pobre.
```

A saída contém uma afirmação como esta (campos auxiliares omitidos aqui):

```json
{
  "afirmacoes": [
    {
      "fonte": {"nome": "levantamento de 2024 do IBGE", "tipo": "documento"},
      "afirmacao": "20% da população é pobre",
      "trecho": "Segundo o levantamento de 2024 do IBGE, 20% da população é pobre."
    }
  ]
}
```

O [exemplo completo de entrada](examples/noticia_demo.txt) e a [saída capturada da API](examples/saida_demo.json) mostram dois casos extraídos e duas falas sem alegação checável que foram omitidas. Os números e documentos desses exemplos são fictícios; o extrator não avaliou se as afirmações são verdadeiras.

O pipeline em [pipeline.py](investigai/pipeline.py) já aceita um agente de fontes opcional e grava relações e referências candidatas em SQLite. Enquanto nenhum agente de fontes for conectado, a pesquisa fica `PENDENTE`. Os contratos e o exemplo de integração estão em [docs/integracao-agente-fontes.md](docs/integracao-agente-fontes.md).

## Executar a etapa atual

Requer Python 3.11+ e uma chave da API OpenAI. Não há dependências Python externas. Defina `OPENAI_API_KEY` no ambiente ou copie [.env.example](.env.example) para `.env` e preencha a chave. O arquivo `.env` é ignorado pelo Git.

```sh
export OPENAI_API_KEY="sua-chave"
python3 -m investigai --file examples/noticia_demo.txt --no-save
```

O comando imprime somente a extração. Sem `--no-save`, o resultado é guardado em `data/investigai.sqlite3`; `--db caminho.sqlite3` escolhe outra base. Também é possível enviar o texto pela entrada padrão. Em Python, use `investigai.extract_claims(texto)` para obter o dicionário serializável em JSON.

## Arquitetura e dados

Os [contratos](investigai/contracts.py) definem a saída tipada do extrator (`ExtractionBatch`) e a entrada e saída do agente de fontes (`SourceResearchRequest` e `SourceResearchResult`). O [adaptador OpenAI](investigai/agents/openai_extractor.py) usa JSON Schema estrito para a extração. O código valida que fonte, afirmação e trecho aparecem literalmente no texto antes de entregar o JSON.

A [base SQLite](investigai/database.py) guarda notícias, fontes citadas, afirmações atribuídas e, quando houver agente de fontes, referências candidatas. O texto da notícia é tratado como dado não confiável. A futura pesquisa de URLs precisará validar endereços antes de acessá-los.

## Testes e avaliação

```sh
python3 -m unittest discover -s tests -v
python3 -m evals.run --validate
python3 -m evals.run --split dev --limit 3
```

Os testes unitários não chamam a API. O [corpus de avaliação](evals/README.md) contém 40 notícias sintéticas: 10 para desenvolvimento e 30 reservadas. Seu gabarito mede apenas a extração de fonte e afirmação, não a veracidade. O último comando faz chamadas à API; reserve o split `holdout` para a avaliação final, depois de fixar as regras e o prompt.

## Trabalho restante

- Implementar a busca e recuperação das fontes originais.
- Definir o contrato e as regras do agente verificador, incluindo tratamento de contexto e evidências insuficientes.
- Integrar a apresentação dos resultados e a revisão humana.
- Avaliar o fluxo completo com notícias reais e gabaritos revisados pelo grupo.

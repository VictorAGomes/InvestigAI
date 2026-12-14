# InvestigAI

InvestigAI é um projeto acadêmico para apoiar a checagem de afirmações em notícias. A proposta é receber uma notícia em texto, identificar afirmações factuais que possam ser verificadas, localizar as fontes originais e comparar cada afirmação com as evidências encontradas. O resultado final deverá mostrar uma conclusão justificada, os links consultados e eventuais ressalvas para revisão humana.

O projeto cobre afirmações com ou sem números e fontes de diferentes tipos, como levantamentos, estudos, documentos públicos, páginas institucionais e declarações verificáveis. O exemplo do IBGE abaixo ilustra o fluxo; o sistema não se limita ao IBGE.

## Fluxo do projeto

| Etapa | Responsabilidade | Estado |
|---|---|---|
| Extrator | Separa afirmações checáveis e registra a fonte e o trecho exatos da notícia. | Implementado |
| Agente de fontes | Procura o documento ou página original associado a cada afirmação. | Primeira versão implementada; busca na web pela Tavily |
| Verificador | Compara a afirmação com a fonte original, considera período e contexto e registra as evidências. | Primeira versão implementada |
| Apresentação | Mostra afirmações, referências e vereditos propostos para revisão humana. | Primeira versão web implementada |

A presença de uma fonte citada na notícia não confirma a afirmação. O verificador compara a alegação com o documento encontrado; os critérios de decisão e os resultados precisam de validação pelo grupo e revisão humana.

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

## Executar a extração

Requer Python 3.11+ e uma chave da API OpenAI. Não há dependências Python externas. Defina `OPENAI_API_KEY` no ambiente ou copie [.env.example](.env.example) para `.env` e preencha a chave. O arquivo `.env` é ignorado pelo Git.

```sh
export OPENAI_API_KEY="sua-chave"
python3 -m investigai --file examples/noticia_demo.txt --no-save
```

O comando imprime somente a extração. Sem `--no-save`, o resultado é guardado em `data/investigai.sqlite3`; `--db caminho.sqlite3` escolhe outra base. Também é possível enviar o texto pela entrada padrão. Em Python, use `investigai.extract_claims(texto)` para obter o dicionário serializável em JSON.

## Buscar as fontes originais

```sh
python3 -m investigai --file examples/noticia_demo.txt --buscar-fontes
```

O [agente de fontes](investigai/agents/source_researcher.py) abre a URL citada, busca na web, lê as páginas com
proteções contra endereços internos e pergunta ao modelo se cada uma é o documento da fonte. O status é decidido
em código: `ENCONTRADA` exige domínio oficial (lista de sufixos em rascunho), identificação da fonte e um trecho
que exista literalmente na página. Nada disso é veredito sobre a afirmação.

Para leis, só vale como original a página com o texto dos artigos, e a busca começa pelos sites que publicam
legislação. Para as demais fontes, o nome precisa aparecer na página.

A busca usa a [Tavily](https://docs.tavily.com/documentation/keyless). Sem `TAVILY_API_KEY` ela funciona com um
limite baixo (responde HTTP 429 quando estoura); para avaliar ou demonstrar, use uma chave no `.env`.
O agente envia à OpenAI e à Tavily a afirmação, o nome da fonte e o trecho da notícia.


| Conjunto | Status correto | `ENCONTRADA` indevida | Referência é o documento original |
|---|---|---|---|
| `dev` (9 casos, usados para ajustar; 2 rodadas iguais) | 7/9 | 0 | 3 de 3 |
| `holdout` (7 casos, 1 rodada, escritos antes dos ajustes) | 3/7 | 0 | 1 de 1 |

Depois dessas rodadas, `un.org`, `unicef.org` e `who.int` entraram na lista, e o caso `src-h3` (Declaração dos
Direitos Humanos) passou de `holdout` para `dev`. Nova rodada de `dev` (10 casos): 8/10, nenhuma `ENCONTRADA`
indevida, 4 de 4 referências certas. O `holdout` restante (6 casos) não foi repetido.

Limites conhecidos: não lê PDF nem páginas montadas por JavaScript; Planalto e IBGE recusam o acesso do agente;
dos organismos internacionais, só ONU, UNICEF e OMS contam como oficiais; uma página inconclusiva ou oficial sem relação
pode impedir o `NAO_ENCONTRADA`.

### Arquiteturas de pesquisa

```sh
python3 -m investigai --file examples/noticia_demo.txt --buscar-fontes --arquitetura unico
```

No [workflow](investigai/agents/source_researcher.py), que continua sendo o padrão, a ordem dos passos é fixa.
No [agente único](investigai/agents/single_researcher.py), o modelo escolhe a cada turno entre `buscar`,
`abrir_pagina` e `encerrar`. Os dois usam a mesma leitura, o mesmo julgamento de página e a mesma decisão de
status. O código do agente único limita 4 buscas, 5 páginas lidas, 12 tentativas e 12 turnos, só abre URL vinda
da busca ou da notícia e não aceita `NAO_ENCONTRADA` quando há resultados sem examinar.

Três regras melhoram o agente único:

1. sem achado, ele só encerra depois de 3 consultas diferentes (o código devolve até 3 pedidos de encerramento);
2. para leis, a primeira busca é feita pelo código, restrita aos sites de legislação;
3. cada resultado da busca traz um resumo, para escolher qual página abrir.

Medição em `dev` (10 casos, 3 rodadas cada, 13/12/2026, `gpt-4o-mini`, web real, sem cache):

| Versão | Status correto | Por rodada | Referência certa / errada | Chamadas | Tokens de entrada | Tempo |
|---|---|---|---|---|---|---|
| Workflow | 21/30 | 7, 7, 7 | 12 / 0 | 79 | 144.892 | 367 s |
| Agente único, antes | 15/30 | 4, 5, 6 | 5 / 1 | 185 | 207.090 | 337 s |
| + regra 1 | 11/30 | 3, 4, 4 | 5 / 0 | 289 | 410.893 | 567 s |
| + regras 1 e 2 | 19/30 | 6, 7, 6 | 10 / 1 | 209 | 292.851 | 448 s |
| + regras 1, 2 e 3 (versão atual) | 20/30 | 5, 7, 8 | 11 / 1 | 251 | 458.390 | 487 s |
| + regras 2 e 3, sem a 1 | 14/30 | 5, 5, 4 | 6 / 0 | 153 | 220.741 | 383 s |

Nenhuma versão marcou `ENCONTRADA` onde não devia. A regra 1 sozinha piorou o resultado, mas tirá-la do conjunto
também piora. A diferença entre 19 e 20 está dentro da variação entre rodadas, então o ganho da regra 3 não está
demonstrado, e ela aumenta os tokens. As versões foram medidas em momentos diferentes, sem cache das respostas da
web. A referência errada é um decreto sobre outro tratado aceito como a Declaração Universal, um erro do julgamento
de página, que é comum às duas arquiteturas. Os casos usados para ajustar são os mesmos da medição; o `holdout`
não foi rodado.

### Multiagente

Na opção [multiagente](investigai/agents/multi_researcher.py), dois pesquisadores independentes recebem a mesma
atribuição: um busca a publicação da instituição e outro busca o documento citado por título, ano ou número.
Cada um propõe uma consulta com saída estruturada e usa a busca web. O coordenador reúne as URLs, prioriza as
oficiais e as encontradas pelos dois; um revisor avalia as páginas com o mesmo julgamento e as mesmas regras de
status do workflow. Falha de um pesquisador não impede o outro. O contrato de entrada e saída é idêntico nas
três opções, e o rastro registra as consultas e ações de cada papel.

```sh
python3 -m investigai --file examples/noticia_demo.txt --buscar-fontes --arquitetura multiagente
python3 -m investigai --file examples/noticia_demo.txt --verificar --arquitetura multiagente
```

A opção multiagente faz ao menos duas chamadas ao modelo para planejar as buscas quando a URL citada não resolve
o caso. Ainda não há uma medição comparativa dela com as outras arquiteturas.

## Verificar as afirmações

```sh
python3 -m investigai --file examples/noticia_demo.txt --verificar
```

Busca as fontes e compara cada afirmação com o documento original pelo
[verificador](investigai/agents/claim_verifier.py). O veredito é uma proposta, a ser validada pelo grupo:

| Veredito | Quando |
|---|---|
| `SUSTENTADA` | O documento diz o mesmo, e todo número da afirmação está no trecho citado |
| `DISTORCIDA` | Trata do mesmo fato, mas muda número, período, recorte, causa ou condição (meia verdade) |
| `CONTRADITA` | O documento diz o contrário |
| `NAO_VERIFICAVEL` | Fonte não confirmada, documento sem trecho sobre o assunto, falha ou dúvida |

O modelo aponta a relação entre o documento e a afirmação; o veredito é decidido em código e exige um trecho que
exista literalmente no documento. Todo resultado pede revisão humana. O veredito aparece em `verificacao` e é
gravado na tabela `claim_verification`. Funciona com as três arquiteturas de busca (`--arquitetura`).

Medição do verificador sozinho, com documentos fixos (13 casos, 3 rodadas, 13/12/2026, `gpt-4o-mini`):
**37 de 39** vereditos esperados e nenhuma `SUSTENTADA` indevida. A primeira versão das instruções fez 34 de 39;
elas foram ajustadas com estes mesmos casos, e o gabarito não foi revisado pelo grupo, então o número não vale
como medição final.

Limites: compara com o texto da página encontrada, que pode ser a **publicação original de uma lei já alterada**;
não lê PDF; e um erro do agente de fontes (página errada) passa para o veredito.

## Interface web
 
A interface em [Streamlit](https://streamlit.io) ([app.py](app.py)) tem uma página para cada arquitetura de
pesquisa de fontes, com workflow, agente único e multiagente, todas utilizando o mesmo fluxo da linha de comando. Cada página explica como a arquitetura decide os passos e mostra, para cada afirmação, o status da fonte, as referências, o veredito proposto, opcional, e o **rastro da pesquisa**: consultas, passos de cada papel no multiagente, páginas examinadas, chamadas ao modelo, tokens e tempo. O resultado de cada arquitetura fica na sessão, e a página "Comparação" mostra as três lado a lado para a mesma notícia. A página "Base de dados" lista as fontes salvas.
 
```sh
pip install -r requirements.txt
streamlit run app.py
```
 
A opção "Salvar na base SQLite" vem desligada, a base guarda uma pesquisa por afirmação e não registra a
arquitetura, então rodar a mesma notícia em duas arquiteturas com a opção ligada faz a última substituir a
anterior. Os números da tela vêm de uma rodada e variam entre rodadas; a medição comparativa está em
`evals.run_sources --arch all`. As chaves são lidas do ambiente ou do `.env`, como na linha de comando, e ficam no servidor. A busca e a verificação fazem chamadas à OpenAI e à Tavily.


## Arquitetura e dados

Os [contratos](investigai/contracts.py) definem a saída tipada do extrator (`ExtractionBatch`) e a entrada e saída do agente de fontes (`SourceResearchRequest` e `SourceResearchResult`). O [adaptador OpenAI](investigai/agents/openai_extractor.py) usa JSON Schema estrito para a extração. O código valida que fonte, afirmação e trecho aparecem literalmente no texto antes de entregar o JSON.

A [base SQLite](investigai/database.py) guarda notícias, fontes citadas, afirmações atribuídas e, quando houver agente de fontes, referências candidatas. O texto da notícia é tratado como dado não confiável. A futura pesquisa de URLs precisará validar endereços antes de acessá-los.

## Testes e avaliação

```sh
python3 -m unittest discover -s tests -v
python3 -m evals.run --validate
python3 -m evals.run --split dev --limit 3
python3 -m evals.run_sources   # agente de fontes, web real (--split holdout para a medição final)
python3 -m evals.run_sources --arch unico
python3 -m evals.run_sources --arch multiagente
python3 -m evals.run_sources --arch all --split dev --repeat 3 --report data/comparacao.json
python3 -m evals.run_verifier --repeat 3   # verificador, documentos fixos
```

Os testes unitários não chamam a API. O [corpus de avaliação](evals/README.md) contém 40 notícias sintéticas: 10 para desenvolvimento e 30 reservadas. Seu gabarito mede apenas a extração de fonte e afirmação. Os comandos `run_sources` e `run_verifier` fazem chamadas à API; reserve o split `holdout` da pesquisa de fontes para a avaliação final, depois de fixar as regras e os prompts.

## Trabalho restante

- Melhorar o agente de fontes: exigir o documento original, ler PDF, revisar a lista de domínios e o gabarito de `evals/source_cases.jsonl`.
- Validar com o grupo os vereditos e critérios do verificador, ampliar os casos e usar o texto vigente das leis.
- Integrar a apresentação dos resultados e a revisão humana.
- Avaliar o fluxo completo com notícias reais e gabaritos revisados pelo grupo.

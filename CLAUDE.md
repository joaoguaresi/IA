# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Sobre o projeto

Este é o repositório do Projeto Integrador de Inteligência Artificial e Sistemas Inteligentes de João F. Guaresi e Laura P. Ricci. O objetivo é construir, do zero, um Large Language Model (LLM), seguindo como referência o livro *"Build a Large Language Model (From Scratch)"*, de Sebastian Raschka (`Livro - Build a Large Language Model.pdf`).

Em vez de usar modelos prontos, cada conceito do livro é implementado manualmente: das leituras iniciais até a arquitetura Transformer completa, o treinamento do modelo, a geração de texto e o fine-tuning final. O projeto começou em 30/07/2026 e a entrega final é em 03/12/2026.

O projeto está na **Sprint 6** (Capítulo 6/7: fine-tuning — ver `Sprints.txt`). As sprints anteriores (0-1: ambiente + Capítulo 1; 2: tokenização, vocabulário, embeddings e positional embeddings; 3: mecanismos de atenção; 4: Transformer Block, modelo GPT e geração de texto; 5: avaliação, loop de treinamento, persistência de pesos e estratégias de geração) já estão implementadas em `src/`, com código, glossário e relatório entregues. O código é **incremental**: cada sprint soma componentes aos já implementados em `src/`, formando o pipeline completo do LLM ao final do semestre.

A Sprint 6 é feita em dupla, dividida verticalmente por capítulo do livro: João (`src/classificacao.py` — fine-tuning para classificação de spam/ham, Entregáveis 3 e 4, já implementado) e Laura (pesos pré-treinados do GPT-2 e instruction fine-tuning, Entregáveis 2 e 5, ainda não implementados nesta sessão). Como nas sprints anteriores, as duas frentes são desacopladas: `src/classificacao.py` só espera um `GPTModel` já construído (pré-treinado ou não) e não sabe nada sobre como os pesos pré-treinados são carregados; `experiments/_modelo_pretreinado.py` é a ponte entre os dois blocos (mesmo papel do `_modelos_para_geracao.py` da Sprint 4): usa `src.pretrained.carregar_pesos_gpt2` se já existir, senão cai para um `GPTModel` com pesos aleatórios, para que o fine-tuning de classificação não fique bloqueado esperando o módulo da Laura.

A Sprint 5 foi feita em dupla, dividida verticalmente: João (`src/treino.py` — avaliação via cross-entropy/perplexity e o loop de treinamento, Entregáveis 2 e 3) e Laura (persistência de pesos via `src/checkpoint.py` e comparação de estratégias de geração pós-treino, Entregáveis 5 e 6). Como na Sprint 4, as duas frentes são desacopladas: `treino.py` não sabe nada sobre salvamento de pesos nem sobre temperatura/top-k, e reaproveita `gerar_texto_greedy`/`texto_para_ids` de `src/geracao.py` (Sprint 4) só para gerar uma amostra de acompanhamento a cada época.

A Sprint 4 foi feita em dupla, dividida verticalmente: João (`src/transformer.py` — Transformer Block e `GPTModel`) e Laura (`src/geracao.py` — inferência e geração autorregressiva). Os dois módulos são desacoplados por design: `geracao.py` aceita qualquer chamável `(batch, tokens) -> (batch, tokens, vocab_size)` como "modelo", então as funções de geração nunca dependeram de `GPTModel` existir para serem desenvolvidas e testadas (ver `experiments/_modelos_para_geracao.py`, que troca automaticamente o modelo provisório pelo `GPTModel` real assim que ele está disponível em `src`).

## Fluxo de trabalho (ciclo por capítulo)

Cada capítulo do livro segue o mesmo ciclo, descrito em `Sprints.txt`:

1. **Leitura orientada** do capítulo correspondente
2. **Glossário técnico** — para cada termo: original em inglês, tradução, definição, função no modelo, relação com outros conceitos e exemplo
3. **Quiz** individual
4. **Implementação** dos conceitos do capítulo (incremental — cada sprint se soma às anteriores)
5. **Experimentação** com diferentes configurações
6. **Análise dos resultados**, relacionando-os aos conceitos estudados (não apenas código/gráficos)

Consulte `Sprints.txt` para os requisitos detalhados de cada sprint antes de trabalhar em qualquer etapa — ele define exatamente o que deve ser lido, implementado e entregue. Os entregáveis não são só código: cada sprint exige glossário atualizado (`glossaries/`), relatório com a análise técnica (`documents/`) e quiz individual.

## Comandos comuns

O ambiente virtual já existe em `.venv/`. Ative-o antes de rodar qualquer comando (PowerShell: `.venv\Scripts\Activate.ps1`; bash: `source .venv/Scripts/activate`).

```
# instalar/atualizar dependências
pip install -r requirements.txt

# validar o ambiente (Python, PyTorch, CUDA, tiktoken, etc.)
python check_environment.py

# rodar todos os testes
python -m unittest discover -s tests

# rodar um único arquivo/teste
python -m unittest tests.test_attention
python -m unittest tests.test_attention.TestCausalAttention.test_futuro_tem_peso_zero

# rodar todos os experimentos de uma sprint em sequência
python experiments/run_all.py            # Sprint 2 (exp01-exp06)
python experiments/run_all_sprint3.py    # Sprint 3 (exp07-exp12)
python experiments/run_all_sprint4.py    # Sprint 4 (exp13-exp17)
python experiments/run_all_sprint5.py    # Sprint 5 (exp18-exp22)
python experiments/run_all_sprint6.py    # Sprint 6 (exp23-exp26)

# rodar um experimento isolado (cada exp*.py também tem um main() executável)
python experiments/exp07_self_attention.py
```

Os scripts em `experiments/` importam `src` via `sys.path` manipulado em `experiments/_comum.py` (que também expõe helpers de impressão de tabela e `salvar_figura`), então funcionam quando chamados diretamente com `python experiments/exp0N_*.py` a partir de qualquer diretório — não é necessário instalar o pacote. Figuras geradas vão para `experiments/figuras/`.

## Arquitetura

O código em `src/` implementa, de ponta a ponta, a entrada de um LLM estilo GPT — do texto bruto aos context vectors do self-attention — como uma sequência de módulos que se encaixam. `src/__init__.py` reexporta a API pública e documenta o fluxo completo:

```
Texto
  -> tokenizer.py / bpe.py          Token IDs
  -> dataset.py                     pares (entrada, alvo) via janela deslizante + DataLoader
  -> embeddings.py                  token embeddings + positional embeddings  = input embeddings
  -> attention.py                   self / causal / multi-head attention      = context vectors
  -> transformer.py                 N x TransformerBlock + LayerNorm final    = logits
  -> geracao.py                     logits -> probabilidades -> próximo token = texto gerado
  -> treino.py                      cross-entropy/perplexity -> loop de treino = pesos ajustados
```

### Sprint 2 — preparação de dados e embeddings

- **`src/tokenizer.py`** — tokenização por regex e vocabulário simples (`SimpleTokenizerV1`/`V2`, com tratamento de tokens desconhecidos via `<|unk|>`).
- **`src/bpe.py`** — tokenização por subpalavras (Byte Pair Encoding): `TiktokenTokenizer` (adaptador do tokenizador oficial do GPT-2 via `tiktoken`) e `BPETokenizerSimples` (implementação didática treinável, sem dependências). `obter_tokenizador_bpe()` devolve o adaptador `tiktoken`.
- **`src/dataset.py`** — transforma Token IDs em pares (entrada, alvo) via janela deslizante (`criar_pares_janela_deslizante`) e os organiza em lotes com `GPTDatasetV1`/`create_dataloader_v1` (Dataset/DataLoader do PyTorch).
- **`src/embeddings.py`** — `GPTEmbedding` soma token embeddings e positional embeddings absolutos, produzindo a entrada esperada pelo self-attention.

### Sprint 3 — mecanismos de atenção

- **`src/attention.py`** — as quatro variantes do Capítulo 3, na ordem em que o livro as constrói: (1) self-attention simplificado sem pesos treináveis (`self_attention_simples`, `attention_scores_simples`, `context_vector_passo_a_passo`); (2) scaled dot-product com `Wq/Wk/Wv` treináveis (`scaled_dot_product_attention`, `SelfAttention_v1`, `SelfAttention_v2`); (3) causal attention com máscara + dropout (`CausalAttention`); (4) multi-head (`MultiHeadAttentionWrapper` empilha cabeças; `MultiHeadAttention` faz o split em uma única projeção). Todas recebem `(batch, num_tokens, d_in)` e devolvem `(batch, num_tokens, d_out)`, e **guardam os pesos de atenção da última chamada em `ultimo_attn_weights`** para permitir visualização sem recalcular. `entropia_dos_pesos` e `numero_de_parametros` são utilitários de análise usados nos experimentos.
- **`src/visualizacao.py`** — renderização das matrizes de atenção com matplotlib (`mapa_de_atencao`, `salvar_mapa`, `grade_de_mapas`); usado pelos experimentos de visualização da Sprint 3.

### Sprint 4 — Transformer Block, modelo GPT e geração de texto

- **`src/transformer.py`** (Entregáveis 2 e 3) — `LayerNorm` e `GELU` implementados do zero (seção 4.2–4.3, não `nn.LayerNorm`/`nn.GELU` do PyTorch); `FeedForward` (expansão de 4x); `TransformerBlock`, que integra `MultiHeadAttention` + LayerNorm + FeedForward + duas conexões residuais (seção 4.5) e repassa `ultimo_attn_weights` como propriedade, no mesmo contrato da Sprint 3; `GPTModel`, que empilha `n_layers` blocos sobre a `GPTEmbedding` e termina em LayerNorm final + `out_head` (Linear sem bias) produzindo logits `(batch, tokens, vocab_size)`. Os defaults de `GPTModel` reproduzem o `GPT_CONFIG_124M` do livro (768/12/12). `memoria_em_mb` e `parametros_por_componente` são utilitários de análise (este último reusa `numero_de_parametros` de `attention.py`).
- **`src/geracao.py`** (Entregável 4) — ciclo de geração autorregressiva (`gerar`, `gerar_texto`, `gerar_texto_greedy`, `gerar_passo_a_passo`), independente de arquitetura: aceita qualquer chamável `(batch, tokens) -> (batch, tokens, vocab_size)` como modelo. Implementa temperatura (`aplicar_temperatura`) e top-k (`aplicar_top_k`) sobre os logits, conversão texto↔Token IDs (`texto_para_ids`/`ids_para_texto`) e métricas de análise (`entropia_da_distribuicao`, `tokens_para_cobrir`, `taxa_de_repeticao`).
- **`experiments/_modelos_para_geracao.py`** — ponte entre os dois módulos: `obter_modelo_gpt()` tenta importar `GPTModel` de `src` e, se ainda não existir, cai para um `ModeloProvisorio` (embeddings + uma camada de atenção) ou um `ModeloBigrama` (contagem de bigramas do corpus, sem rede neural) — assim os experimentos de geração nunca ficam bloqueados pela implementação da arquitetura.

### Sprint 5 — avaliação, treinamento, persistência e geração pós-treino

- **`src/treino.py`** (Entregáveis 2 e 3, João) — `calcular_perda_lote`/`calcular_perda_loader` (seção 5.1: cross-entropy sobre um lote ou sobre um `DataLoader` inteiro) e `perplexidade` (`e^perda`, mais interpretável que a perda crua); `avaliar_modelo` alterna o modelo para `eval()` sem dropout, mede treino/validação e volta para `train()`; `treinar_modelo` é o loop central (seção 5.2: zero_grad → perda → backward → otimizador.step(), com avaliação periódica e uma amostra de texto gerada ao final de cada época via `gerar_e_imprimir_amostra`, que reaproveita `gerar_texto_greedy` da Sprint 4 em vez de reimplementar geração); `plotar_perdas` desenha a curva de perda de treino/validação por época (Figura 5.12 do livro) sem chamar `plt.show()`, devolvendo a `Figure` para o experimento salvar. Nenhuma função deste módulo imprime nada — isso fica a cargo dos scripts em `experiments/`.
- **`src/checkpoint.py`** (Entregável 6, Laura) — salvamento/carregamento de `state_dict` + configuração + metadados (`salvar_checkpoint`/`carregar_checkpoint`/`carregar_modelo`), restauração do estado do otimizador (`restaurar_otimizador`) e utilidades de inspeção (`resumir_checkpoint`, `mesmos_pesos`, `tamanho_do_arquivo_mb`).
- Comparação de estratégias de geração pós-treino (Entregável 5, Laura) — `exp22`, usando `src/geracao.py` (Sprint 4) sobre o modelo treinado/salvo.

### Sprint 6 — fine-tuning (em andamento)

- **`src/classificacao.py`** (Entregáveis 3 e 4, João) — fine-tuning para classificação de spam/ham sobre o SMS Spam Collection (Capítulo 6): download e leitura (`baixar_dataset_spam`/`carregar_exemplos_spam`), balanceamento por undersampling e divisão 70/10/20 (`balancear_dataset_spam`/`dividir_dataset_spam`), tokenização com padding (`SpamDataset`/`criar_dataloaders_spam`), adaptação do `GPTModel` (`adaptar_para_classificacao`: congela tudo, troca `out_head` por uma `Linear(emb_dim, num_classes)`, destrava os últimos blocos + `LayerNorm` final), perda/acurácia na última posição da sequência (`calcular_perda_lote_classificacao`, `calcular_acuracia_loader`), o loop de treino (`treinar_classificador`, mesma estrutura de `treinar_modelo` mas sem amostra de texto) e a avaliação completa com precisão/revocação/F1 (`avaliar_classificador`, sem depender de `scikit-learn`).
- **`experiments/_modelo_pretreinado.py`** — ponte entre os dois blocos da Sprint 6 (mesmo papel do `_modelos_para_geracao.py` da Sprint 4): `obter_modelo_pretreinado()` usa `src.pretrained.carregar_pesos_gpt2` se já existir, senão devolve um `GPTModel` com pesos aleatórios na mesma configuração.
- Pesos pré-treinados do GPT-2 e instruction fine-tuning (Entregáveis 2 e 5, Laura) — ainda não implementado nesta sessão.

### Integração e dados

- **`src/pipeline.py`** — integra as etapas da Sprint 2 (`executar_pipeline`) e resume as dimensões produzidas em cada uma (`ResultadoPipeline`), usado pelos experimentos para inspecionar o pipeline de ponta a ponta.
- **`src/dados.py`** — carrega o corpus de treinamento, priorizando `data/the-verdict.txt` (se baixado) sobre `data/amostra.txt`.
- Todos os tokenizadores (`SimpleTokenizerV1/V2`, `TiktokenTokenizer`, `BPETokenizerSimples`) compartilham a mesma interface (`encode`, `decode`, `n_vocab`, `nome`), o que permite trocá-los livremente em `dataset.py` e `pipeline.py`.

`experiments/exp0N_*.py` espelham as seções do capítulo da sprint (um script por subtópico) e reutilizam utilidades de `experiments/_comum.py`. Sprint 2: `exp01`-`exp06` (tokenização, vocabulário/Token IDs, janela deslizante, DataLoader, embeddings, pipeline completo). Sprint 3: `exp07`-`exp12` (self-attention, scaled dot-product, causal, multi-head, visualizações das matrizes, integração com a saída da Sprint 2). Sprint 4: `exp13`-`exp15` (Transformer Block, modelo GPT completo e parâmetros, experimentos de arquitetura — n_layers/num_heads/emb_dim/dropout/contexto) e `exp16`-`exp17` (geração autorregressiva, temperatura e top-k). Sprint 5: `exp18` (cross-entropy/perplexity passo a passo + perda inicial do corpus), `exp19` (treino de verdade de um GPTModel pequeno sobre `data/amostra.txt`, com gráfico de perdas), `exp20` (variação de número de épocas e de learning rate, sinais de overfitting), `exp21` (salvamento/carregamento de checkpoint) e `exp22` (estratégias de geração pós-treino). Sprint 6: `exp23` (fine-tuning de classificação: dataset, congelamento de camadas, treino) e `exp24` (avaliação do classificador no conjunto de teste, com linha de base sem fine-tuning) — `exp25`-`exp26` (pesos pré-treinados e instruction fine-tuning) ficam para a Laura. Os scripts auxiliares `_treino_demo.py` (Sprint 5) e `_classificacao_demo.py` (Sprint 6) concentram a preparação de dados/modelo compartilhada entre os experimentos de cada bloco, para que todos usem exatamente o mesmo modelo treinado. `run_all_sprintN.py` detecta os `expNN` de cada sprint dinamicamente (por `glob`), então roda mesmo que só parte dos experimentos exista.

## Estrutura do repositório

- `src/` — biblioteca do pipeline do LLM (ver Arquitetura acima), reexportada via `src/__init__.py`.
- `experiments/` — scripts de experimentação, um por subtópico, com um `run_all*.py` por sprint. Figuras em `experiments/figuras/`.
- `tests/` — testes `unittest` (compatíveis com `pytest`) para os módulos de `src/`.
- `data/` — corpus de treinamento (`amostra.txt`, atualmente o único presente; `src/dados.py` usa `data/the-verdict.txt` em seu lugar automaticamente se ele for baixado).
- `glossaries/` — glossários técnicos cumulativos, um por integrante (`Glossary - João.md`, `Glossary - Laura`). Cada nova sprint acrescenta uma seção `# Glossário — Capítulo N`. Cada termo segue o formato: termo original, tradução, definição, função no modelo, relação com outros conceitos, exemplo.
- `documents/` — relatórios por capítulo (ex.: `Capítulo 2 - Relatório da Sprint 2.docx`, `Capítulo 3 - Relatório da Sprint 3.docx`), com a análise dos resultados exigida por cada Sprint.
- `Livro - Build a Large Language Model.pdf` — referência principal do projeto.
- `Projeto Final.pdf` — enunciado/critérios de avaliação do projeto integrador.
- `Sprints.txt` — especificação de cada sprint (objetivos, atividades e entregáveis).
- `README.md` — descrição do projeto e critérios de avaliação.

## Convenções

- Arquivos de glossário por pessoa seguem o padrão `Glossary - <Nome>` (sem extensão consistente — alguns são `.md`, outros texto puro). São cumulativos: cada sprint adiciona a seção do novo capítulo sem remover as anteriores.
- Todo o conteúdo (glossários, relatórios, commits, docstrings, nomes de funções/variáveis) é escrito em português do Brasil — incluindo o código em `src/` e `experiments/`, que usa nomes em português (`tokenizar`, `construir_vocabulario`, `criar_pares_janela_deslizante`, `entropia_dos_pesos`) mesmo ao envolver termos técnicos do livro em inglês (Token IDs, embeddings, self-attention). Nomes consagrados de classes/APIs do livro são mantidos como no original (`SelfAttention_v2`, `MultiHeadAttention`, `create_dataloader_v1`).
- Cada módulo/função em `src/` referencia no docstring a seção do capítulo do livro que implementa — mantenha esse vínculo ao adicionar código novo.
- Código novo é organizado de forma incremental (cada sprint constrói sobre os componentes das anteriores) e sua API pública é adicionada aos imports e ao `__all__` de `src/__init__.py`, agrupada por sprint. O pipeline final integra tokenização → embeddings → atenção → Transformer → treinamento → geração → fine-tuning.
- Módulos de atenção expõem os pesos da última passada em `ultimo_attn_weights`; experimentos de visualização dependem disso — preserve esse contrato ao mexer em `src/attention.py` ou em `TransformerBlock`/`GPTModel` (`src/transformer.py`), que o repassam.
- `src/geracao.py` não depende de `GPTModel`: qualquer chamável `(batch, tokens) -> (batch, tokens, vocab_size)` serve como "modelo" nas funções de geração. Ao alterar a assinatura de `GPTModel.forward`, verifique `experiments/_modelos_para_geracao.py` (que importa `GPTModel` de `src` por reflexão) e `tests/test_geracao.py`.
- Funções de `src/treino.py` nunca imprimem nem chamam `plt.show()` — devolvem valores (perdas, amostras de texto, a `Figure` de `plotar_perdas`) para que `experiments/` decida o que fazer com eles, a mesma separação já usada em `src/visualizacao.py` (Sprint 3) e em `gerar_passo_a_passo` (Sprint 4). `src/classificacao.py` segue a mesma convenção.
- `src/classificacao.py` (Sprint 6) espera qualquer `GPTModel` já construído, pré-treinado ou não — não sabe como os pesos pré-treinados são obtidos. Datasets baixados em tempo de execução (ex.: `data/sms_spam_collection.tsv`) não são commitados; ao adicionar um novo, inclua o caminho em `.gitignore`. Classificação sempre usa os logits da ÚLTIMA posição da sequência (`logits_do_ultimo_token`), nunca a média nem a primeira posição, por causa da máscara causal.

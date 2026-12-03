# IA
Alunos: Laura P. Ricci e João F. Guaresi
Descritivo do Projeto:
Esse é o nosso projeto integrador de Inteligência Artificial e Sistemas Inteligentes. A proposta é construirmos um Large Language Model, usando como referência o livro "Build a Large Language Model (From Scratch)", do Sebastian Raschka.

Em vez de usar modelos prontos, vamos implementar cada conhecimento do livro no nosso próprio LLM: começando pelas leituras dos capítulos e implementação do aprendizado, até chegar na arquitetura Transformer completa, no treinamento do modelo, na geração de texto e com fine-tuning(ajuste fino) no final.

Seguimos um ciclo que se repete a cada capítulo: leitura orientada → glossário técnico → quiz → implementação → experimentação → análise dos resultados. Cada etapa vai se somando à anterior, então nosso modelo vai crescendo ao longo do semestre, nosso projeto começou em 30/07/2026 e a entrega final será em 03/12/2026.

Avaliações do Projeto:
Quizzes individuais: 15%
Implementações e glossários: 25%
Modelo LLM integrado: 25%
Experimentação e análise: 15%
Documentação técnica: 10%
Apresentação individual: 10%

Ao final sera entregue um repositório com a evolução do nosso projeto, o glossário do livro e um relatório técnico com os resultados que obtivemos.

## Status atual

Todas as Sprints (0 a 6) estão implementadas: tokenização e embeddings, mecanismos de atenção, Transformer Block e modelo GPT completo, avaliação/treinamento/geração de texto, salvamento e carregamento de pesos, e por fim fine-tuning (classificação de spam/ham e ajuste por instruções) com pesos pré-treinados do GPT-2.

## Estrutura do repositório

- `src/` — biblioteca do modelo: tokenização (`tokenizer.py`, `bpe.py`), embeddings e dataset (`embeddings.py`, `dataset.py`, `dados.py`), atenção (`attention.py`), arquitetura GPT (`transformer.py`), treinamento e avaliação (`treino.py`), checkpoints (`checkpoint.py`), geração de texto (`geracao.py`), pesos pré-treinados do GPT-2 (`pretrained.py`), fine-tuning para classificação (`classificacao.py`) e fine-tuning por instrução (`instrucoes.py`).
- `experiments/` — um script por experimento (`expNN_*.py`), mais os orquestradores `run_all_sprintN.py` que rodam todos os experimentos de uma Sprint.
- `tests/` — testes automatizados (`unittest`) de cada módulo de `src/`.
- `glossaries/` — glossário técnico individual (um arquivo por integrante), cumulativo a cada capítulo.
- `documents/` — relatórios técnicos de cada Sprint, em `.docx`.

## Como executar

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python -m unittest discover -s tests     # roda todos os testes
python experiments/run_all.py             # roda todos os experimentos
python experiments/run_all_sprint6.py     # roda só os experimentos da Sprint 6
```

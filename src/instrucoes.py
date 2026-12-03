"""
Fine-tuning para seguir instruções (Sprint 6, Entregável 5 — Capítulo 7).

Etapas, na ordem do capítulo:

1. Dataset (seção 7.2): 1.100 pares instrução/entrada/resposta publicados
   com o livro, salvos em `data/instruction-data.json`.
2. Formatação do prompt (7.2): estilo Alpaca — um cabeçalho fixo, a
   instrução, a entrada (quando existe) e o marcador `### Response:`.
3. Divisão (7.2): 85% treino, 10% teste, 5% validação.
4. Lotes (7.3): `collate_instrucoes` iguala o comprimento das sequências de
   cada lote com o token `<|endoftext|>` (50256), desloca os alvos uma
   posição e troca o padding dos alvos por -100 — exceto o primeiro, que
   ensina o modelo a terminar a resposta. A perda (`cross_entropy`, com
   `ignore_index=-100` por padrão) passa a ignorar essas posições.
5. Treino (7.6): reaproveita `treinar_modelo` da Sprint 5 sem alterações —
   o fine-tuning por instrução é o mesmo objetivo de prever o próximo token,
   só que sobre textos no formato instrução -> resposta.
6. Respostas (7.7): gera a continuação do prompt e extrai o trecho depois de
   `### Response:`; `f1_de_palavras` dá uma medida simples de proximidade com
   a resposta de referência (o livro usa um segundo LLM como avaliador).
"""

from __future__ import annotations

import json
import pathlib
import random
import re
from collections import Counter
from functools import partial
from typing import Dict, List, Optional, Sequence, Tuple

import requests
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .geracao import gerar, ids_para_texto, texto_para_ids

PASTA_DADOS = pathlib.Path(__file__).resolve().parents[1] / "data"
ARQUIVO_INSTRUCOES = PASTA_DADOS / "instruction-data.json"
URL_INSTRUCOES = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
    "ch07/01_main-chapter-code/instruction-data.json"
)

PAD_TOKEN_ID = 50256          # <|endoftext|> do GPT-2, usado como padding
IGNORE_INDEX = -100           # posições ignoradas pela cross_entropy
MARCADOR_RESPOSTA = "### Response:"

Exemplo = Dict[str, str]


# --------------------------------------------------------------------------- #
# 1. Dataset
# --------------------------------------------------------------------------- #
def baixar_dataset_instrucoes(
    caminho: pathlib.Path = ARQUIVO_INSTRUCOES,
    url: str = URL_INSTRUCOES,
) -> pathlib.Path:
    """Baixa o dataset de instruções do livro (só na primeira vez)."""
    if caminho.exists():
        return caminho
    resposta = requests.get(url, timeout=30)
    resposta.raise_for_status()
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(resposta.text, encoding="utf-8")
    return caminho


def carregar_dataset_instrucoes(caminho: pathlib.Path = ARQUIVO_INSTRUCOES) -> List[Exemplo]:
    """Lista de dicionários com as chaves `instruction`, `input` e `output`."""
    with open(caminho, encoding="utf-8") as arquivo:
        dados = json.load(arquivo)
    for i, exemplo in enumerate(dados):
        if not {"instruction", "input", "output"} <= set(exemplo):
            raise ValueError(f"exemplo {i} sem as chaves instruction/input/output")
    return dados


# --------------------------------------------------------------------------- #
# 2. Formatação do prompt (estilo Alpaca)
# --------------------------------------------------------------------------- #
def formatar_entrada(exemplo: Exemplo) -> str:
    """
    Prompt sem a resposta: cabeçalho + instrução + entrada opcional.

    Quando `input` está vazio, a seção `### Input:` é omitida.
    """
    texto = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{exemplo['instruction']}"
    )
    if exemplo.get("input"):
        texto += f"\n\n### Input:\n{exemplo['input']}"
    return texto


def formatar_exemplo_completo(exemplo: Exemplo) -> str:
    """Prompt + resposta esperada — o texto que o modelo vê no treino."""
    return formatar_entrada(exemplo) + f"\n\n{MARCADOR_RESPOSTA}\n{exemplo['output']}"


# --------------------------------------------------------------------------- #
# 3. Divisão treino / teste / validação
# --------------------------------------------------------------------------- #
def dividir_dataset_instrucoes(
    dados: Sequence[Exemplo],
    frac_treino: float = 0.85,
    frac_teste: float = 0.10,
    embaralhar: bool = False,
    seed: int = 123,
) -> Tuple[List[Exemplo], List[Exemplo], List[Exemplo]]:
    """
    Devolve `(treino, teste, validacao)`; a validação fica com o restante.

    Por padrão mantém a ordem do arquivo, como no livro (935/110/55 para os
    1.100 exemplos).
    """
    if not (0 < frac_treino < 1 and 0 <= frac_teste < 1 and frac_treino + frac_teste <= 1):
        raise ValueError("frações inválidas")
    dados = list(dados)
    if embaralhar:
        random.Random(seed).shuffle(dados)
    n_treino = int(len(dados) * frac_treino)
    n_teste = int(len(dados) * frac_teste)
    return (
        dados[:n_treino],
        dados[n_treino:n_treino + n_teste],
        dados[n_treino + n_teste:],
    )


# --------------------------------------------------------------------------- #
# 4. Dataset, padding e máscara dos alvos
# --------------------------------------------------------------------------- #
class DatasetInstrucoes(Dataset):
    """Guarda cada exemplo já formatado e tokenizado (seção 7.3)."""

    def __init__(self, dados: Sequence[Exemplo], tokenizador) -> None:
        self.dados = list(dados)
        self.ids_codificados = [
            tokenizador.encode(formatar_exemplo_completo(e)) for e in self.dados
        ]

    def __len__(self) -> int:
        return len(self.dados)

    def __getitem__(self, indice: int) -> List[int]:
        return self.ids_codificados[indice]


def collate_instrucoes(
    lote: Sequence[Sequence[int]],
    pad_token_id: int = PAD_TOKEN_ID,
    ignore_index: int = IGNORE_INDEX,
    allowed_max_length: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Monta `(entradas, alvos)` de um lote de sequências de tamanhos diferentes.

    1. acrescenta um `<|endoftext|>` ao fim de cada sequência e completa com
       padding até o tamanho da maior do lote (+1);
    2. entradas = sequência sem o último token; alvos = sequência deslocada
       uma posição à esquerda (próximo token);
    3. nos alvos, todo padding depois do primeiro `<|endoftext|>` vira
       `ignore_index` — o primeiro fica, para o modelo aprender a parar;
    4. se `allowed_max_length` for dado, corta as sequências nesse tamanho.
    """
    if not lote:
        raise ValueError("lote vazio")
    tamanho_max = max(len(item) + 1 for item in lote)

    entradas, alvos = [], []
    for item in lote:
        novo = list(item) + [pad_token_id]
        preenchido = novo + [pad_token_id] * (tamanho_max - len(novo))
        entrada = torch.tensor(preenchido[:-1])
        alvo = torch.tensor(preenchido[1:])

        posicoes_pad = torch.nonzero(alvo == pad_token_id).squeeze(1)
        if posicoes_pad.numel() > 1:
            alvo[posicoes_pad[1:]] = ignore_index

        if allowed_max_length is not None:
            entrada = entrada[:allowed_max_length]
            alvo = alvo[:allowed_max_length]
        entradas.append(entrada)
        alvos.append(alvo)

    entradas_t = torch.stack(entradas)
    alvos_t = torch.stack(alvos)
    if device is not None:
        entradas_t, alvos_t = entradas_t.to(device), alvos_t.to(device)
    return entradas_t, alvos_t


def criar_dataloaders_instrucoes(
    treino: Sequence[Exemplo],
    validacao: Sequence[Exemplo],
    teste: Sequence[Exemplo],
    tokenizador,
    batch_size: int = 8,
    allowed_max_length: Optional[int] = 1024,
    seed: int = 123,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """DataLoaders de treino (embaralhado, `drop_last`), validação e teste."""
    collate = partial(collate_instrucoes, allowed_max_length=allowed_max_length)
    gerador = torch.Generator().manual_seed(seed)

    def loader(dados, embaralhar):
        return DataLoader(
            DatasetInstrucoes(dados, tokenizador),
            batch_size=batch_size,
            collate_fn=collate,
            shuffle=embaralhar,
            drop_last=embaralhar,
            generator=gerador if embaralhar else None,
            num_workers=0,
        )

    return loader(treino, True), loader(validacao, False), loader(teste, False)


def estatisticas_de_comprimento(dados: Sequence[Exemplo], tokenizador) -> Dict[str, float]:
    """Mínimo, média e máximo de tokens por exemplo formatado."""
    tamanhos = [len(tokenizador.encode(formatar_exemplo_completo(e))) for e in dados]
    return {
        "min": min(tamanhos),
        "media": sum(tamanhos) / len(tamanhos),
        "max": max(tamanhos),
    }


def fracao_de_alvos_ignorados(alvos: torch.Tensor, ignore_index: int = IGNORE_INDEX) -> float:
    """Proporção das posições de um lote que não entram na perda."""
    return float((alvos == ignore_index).float().mean())


# --------------------------------------------------------------------------- #
# 5. Geração e avaliação das respostas
# --------------------------------------------------------------------------- #
def extrair_resposta(texto_gerado: str, prompt: str) -> str:
    """Remove o prompt e o marcador `### Response:` do texto gerado."""
    resposta = texto_gerado[len(prompt):] if texto_gerado.startswith(prompt) else texto_gerado
    resposta = resposta.replace(MARCADOR_RESPOSTA, "", 1)
    return resposta.replace("<|endoftext|>", "").strip()


def gerar_resposta(
    modelo: nn.Module,
    tokenizador,
    exemplo: Exemplo,
    max_novos_tokens: int = 50,
    device: Optional[torch.device] = None,
    eos_id: int = PAD_TOKEN_ID,
) -> str:
    """
    Resposta do modelo (greedy) para um exemplo, já sem o prompt.

    O prompt termina em `### Response:\\n`, como no treino, para que o modelo
    continue exatamente do ponto em que a resposta começa.
    """
    prompt = formatar_entrada(exemplo) + f"\n\n{MARCADOR_RESPOSTA}\n"
    modelo.eval()
    idx = texto_para_ids(prompt, tokenizador, device=device)
    saida = gerar(
        modelo, idx, max_novos_tokens, modelo.context_length,
        temperatura=0.0, eos_id=eos_id,
    )
    return extrair_resposta(ids_para_texto(saida, tokenizador), prompt)


def _palavras(texto: str) -> List[str]:
    return re.findall(r"\w+", texto.lower())


def f1_de_palavras(previsto: str, esperado: str) -> float:
    """
    F1 entre as palavras da resposta gerada e as da resposta de referência
    (sobreposição de palavras, sem considerar a ordem). 1.0 = mesmas palavras.
    """
    p, e = _palavras(previsto), _palavras(esperado)
    if not p or not e:
        return float(p == e)
    comuns = sum((Counter(p) & Counter(e)).values())
    if comuns == 0:
        return 0.0
    precisao, revocacao = comuns / len(p), comuns / len(e)
    return 2 * precisao * revocacao / (precisao + revocacao)


def avaliar_respostas(
    modelo: nn.Module,
    tokenizador,
    exemplos: Sequence[Exemplo],
    max_novos_tokens: int = 50,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """
    Gera a resposta para cada exemplo e compara com a referência.

    Devolve as respostas, o F1 de cada uma, o F1 médio e a fração de
    respostas idênticas à referência (ignorando maiúsculas e pontuação).
    """
    respostas = [
        gerar_resposta(modelo, tokenizador, e, max_novos_tokens, device) for e in exemplos
    ]
    f1s = [f1_de_palavras(r, e["output"]) for r, e in zip(respostas, exemplos)]
    exatas = [_palavras(r) == _palavras(e["output"]) for r, e in zip(respostas, exemplos)]
    return {
        "respostas": respostas,
        "f1": f1s,
        "f1_medio": sum(f1s) / len(f1s) if f1s else 0.0,
        "exatas": sum(exatas) / len(exatas) if exatas else 0.0,
    }

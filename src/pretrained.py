"""
Pesos pré-treinados do GPT-2 no nosso GPTModel (Sprint 6, Entregável 2).

Corresponde à seção 5.5 do livro ("Loading pretrained weights from OpenAI").
O livro baixa o checkpoint original em TensorFlow; aqui usamos a mesma
publicação da OpenAI no formato `safetensors` (repositório
`openai-community/gpt2` do Hugging Face), lida manualmente — sem depender de
TensorFlow, `transformers` ou da biblioteca `safetensors`.

Etapas:

1. `config_gpt2` / `criar_modelo_gpt2`: a arquitetura do GPT-2 expressa nos
   hiperparâmetros do nosso `GPTModel` (qkv_bias=True, contexto 1024).
2. `baixar_pesos_gpt2`: baixa o arquivo uma única vez para
   `checkpoints/gpt2/<tamanho>/` (pasta já ignorada pelo git).
3. `ler_safetensors`: interpreta o formato — 8 bytes com o tamanho do
   cabeçalho, um cabeçalho JSON (nome -> dtype, shape, offsets) e os bytes
   brutos dos tensores.
4. `mapear_pesos_gpt2`: traduz os nomes da OpenAI para os nomes do nosso
   modelo. Duas diferenças exigem cuidado:
   * as camadas lineares do GPT-2 (`Conv1D`) guardam a matriz como
     (entrada, saída), enquanto `nn.Linear` usa (saída, entrada) -> transpor;
   * Q, K e V vêm concatenados em `c_attn` -> dividir em três partes.
5. `carregar_pesos_no_modelo`: copia tensor a tensor, conferindo o shape de
   cada um e que nenhum parâmetro do modelo ficou sem peso.

`carregar_pesos_gpt2(modelo, tamanho)` junta tudo e é a função usada pela
ponte `experiments/_modelo_pretreinado.py`. Ela verifica a compatibilidade da
arquitetura ANTES de baixar qualquer coisa, para que um modelo de
configuração reduzida falhe rápido (e a ponte caia nos pesos aleatórios).
"""

from __future__ import annotations

import json
import pathlib
import struct
from typing import Dict, List, Optional, Tuple

import requests
import torch
from torch import nn

from .transformer import GPTModel

RAIZ = pathlib.Path(__file__).resolve().parents[1]
PASTA_PESOS = RAIZ / "checkpoints" / "gpt2"

URL_HF = "https://huggingface.co/{repositorio}/resolve/main/model.safetensors"
REPOSITORIOS_GPT2 = {
    "124M": "openai-community/gpt2",
    "355M": "openai-community/gpt2-medium",
    "774M": "openai-community/gpt2-large",
    "1558M": "openai-community/gpt2-xl",
}

# Hiperparâmetros comuns a todos os tamanhos do GPT-2.
CONFIG_BASE_GPT2 = dict(
    vocab_size=50257,
    context_length=1024,
    drop_rate=0.0,
    qkv_bias=True,
)

# O que muda entre os tamanhos (Tabela da seção 5.5 do livro).
TAMANHOS_GPT2 = {
    "124M": dict(emb_dim=768, n_layers=12, num_heads=12),
    "355M": dict(emb_dim=1024, n_layers=24, num_heads=16),
    "774M": dict(emb_dim=1280, n_layers=36, num_heads=20),
    "1558M": dict(emb_dim=1600, n_layers=48, num_heads=25),
}

_DTYPES_SAFETENSORS = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F64": torch.float64,
}


# --------------------------------------------------------------------------- #
# 1. Configuração
# --------------------------------------------------------------------------- #
def _validar_tamanho(tamanho: str) -> None:
    if tamanho not in TAMANHOS_GPT2:
        raise ValueError(
            f"tamanho '{tamanho}' desconhecido; use um de {list(TAMANHOS_GPT2)}"
        )


def config_gpt2(
    tamanho: str = "124M",
    context_length: int = 1024,
    drop_rate: float = 0.0,
) -> dict:
    """
    Configuração do GPTModel equivalente ao GPT-2 do `tamanho` pedido.

    `context_length` pode ser menor que 1024 (o embedding posicional é
    recortado no carregamento), nunca maior: o GPT-2 só aprendeu 1024 posições.
    """
    _validar_tamanho(tamanho)
    if not 1 <= context_length <= CONFIG_BASE_GPT2["context_length"]:
        raise ValueError("context_length do GPT-2 deve estar entre 1 e 1024")
    config = dict(CONFIG_BASE_GPT2)
    config.update(TAMANHOS_GPT2[tamanho])
    config.update(context_length=context_length, drop_rate=drop_rate)
    return config


def criar_modelo_gpt2(
    tamanho: str = "124M",
    context_length: int = 1024,
    drop_rate: float = 0.0,
    seed: int = 123,
) -> GPTModel:
    """GPTModel com a arquitetura do GPT-2, ainda com pesos aleatórios."""
    return GPTModel(seed=seed, **config_gpt2(tamanho, context_length, drop_rate))


def problemas_de_compatibilidade(modelo: GPTModel, tamanho: str = "124M") -> List[str]:
    """
    Lista o que impede `modelo` de receber os pesos do GPT-2 `tamanho`
    (lista vazia = compatível). Não baixa nada.
    """
    _validar_tamanho(tamanho)
    esperado = TAMANHOS_GPT2[tamanho]
    problemas = []
    if modelo.vocab_size != CONFIG_BASE_GPT2["vocab_size"]:
        problemas.append(f"vocab_size={modelo.vocab_size} (esperado 50257)")
    for chave in ("emb_dim", "n_layers", "num_heads"):
        if getattr(modelo, chave) != esperado[chave]:
            problemas.append(f"{chave}={getattr(modelo, chave)} (esperado {esperado[chave]})")
    if modelo.context_length > CONFIG_BASE_GPT2["context_length"]:
        problemas.append(f"context_length={modelo.context_length} (máximo 1024)")
    if modelo.blocos and modelo.blocos[0].atencao.W_query.bias is None:
        problemas.append("qkv_bias=False (o GPT-2 usa bias em Q, K e V)")
    return problemas


# --------------------------------------------------------------------------- #
# 2. Download
# --------------------------------------------------------------------------- #
def caminho_pesos_gpt2(tamanho: str = "124M", pasta: pathlib.Path = PASTA_PESOS) -> pathlib.Path:
    """Onde o arquivo `model.safetensors` do tamanho pedido fica guardado."""
    _validar_tamanho(tamanho)
    return pathlib.Path(pasta) / tamanho / "model.safetensors"


def baixar_pesos_gpt2(
    tamanho: str = "124M",
    pasta: pathlib.Path = PASTA_PESOS,
    url: Optional[str] = None,
    verbose: bool = True,
) -> pathlib.Path:
    """
    Baixa os pesos oficiais do GPT-2 (formato safetensors) uma única vez.

    O download vai para um arquivo `.parte` e só é renomeado no fim, então
    uma interrupção nunca deixa um arquivo incompleto passando por válido.
    """
    caminho = caminho_pesos_gpt2(tamanho, pasta)
    if caminho.exists():
        return caminho

    url = url or URL_HF.format(repositorio=REPOSITORIOS_GPT2[tamanho])
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix(".parte")

    with requests.get(url, stream=True, timeout=60) as resposta:
        resposta.raise_for_status()
        total = int(resposta.headers.get("content-length", 0))
        baixados, proximo_aviso = 0, 0.1
        if verbose:
            print(f"[download] GPT-2 {tamanho}: {total / 1024**2:.0f} MB de {url}")
        with open(temporario, "wb") as arquivo:
            for bloco in resposta.iter_content(chunk_size=1 << 20):
                arquivo.write(bloco)
                baixados += len(bloco)
                if verbose and total and baixados / total >= proximo_aviso:
                    print(f"[download] {baixados / total:.0%}")
                    proximo_aviso += 0.1

    if total and temporario.stat().st_size != total:
        temporario.unlink()
        raise IOError("download incompleto dos pesos do GPT-2; tente novamente")
    temporario.replace(caminho)
    return caminho


# --------------------------------------------------------------------------- #
# 3. Leitura do formato safetensors
# --------------------------------------------------------------------------- #
def ler_safetensors(caminho: pathlib.Path) -> Dict[str, torch.Tensor]:
    """
    Lê um arquivo `.safetensors` e devolve {nome: tensor}.

    Formato: [8 bytes: N, inteiro little-endian] [N bytes: cabeçalho JSON]
    [bytes dos tensores]. Para cada tensor o cabeçalho informa dtype, shape e
    o intervalo `data_offsets` (relativo ao início da área de dados).
    """
    with open(caminho, "rb") as arquivo:
        (n_cabecalho,) = struct.unpack("<Q", arquivo.read(8))
        cabecalho = json.loads(arquivo.read(n_cabecalho))
        dados = bytearray(arquivo.read())

    tensores: Dict[str, torch.Tensor] = {}
    for nome, info in cabecalho.items():
        if nome == "__metadata__":
            continue
        if info["dtype"] not in _DTYPES_SAFETENSORS:
            raise ValueError(f"dtype {info['dtype']} não suportado ({nome})")
        dtype = _DTYPES_SAFETENSORS[info["dtype"]]
        inicio, fim = info["data_offsets"]
        tamanho_item = torch.empty((), dtype=dtype).element_size()
        n_elementos = (fim - inicio) // tamanho_item
        if n_elementos == 0:
            tensores[nome] = torch.empty(info["shape"], dtype=dtype)
            continue
        tensor = torch.frombuffer(dados, dtype=dtype, count=n_elementos, offset=inicio)
        tensores[nome] = tensor.reshape(info["shape"])
    return tensores


# --------------------------------------------------------------------------- #
# 4. Mapeamento de nomes OpenAI -> GPTModel
# --------------------------------------------------------------------------- #
def _sem_prefixo(pesos_hf: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """O arquivo do Hub não tem prefixo; o gerado por `save_pretrained` usa "transformer."."""
    prefixo = "transformer."
    return {
        (nome[len(prefixo):] if nome.startswith(prefixo) else nome): tensor
        for nome, tensor in pesos_hf.items()
    }


def mapear_pesos_gpt2(
    pesos_hf: Dict[str, torch.Tensor],
    n_layers: int,
    context_length: int = 1024,
) -> Dict[str, torch.Tensor]:
    """
    Traduz os pesos do GPT-2 para os nomes do `state_dict` do nosso GPTModel.

    | GPT-2 (OpenAI)            | GPTModel                                  | ajuste            |
    |---------------------------|-------------------------------------------|-------------------|
    | wte                       | embeddings.tok_emb  e  out_head           | weight tying      |
    | wpe                       | embeddings.pos_emb                        | recorte [:ctx]    |
    | h.i.ln_1 / ln_2           | blocos.i.norm1 / norm2 (scale, shift)     | -                 |
    | h.i.attn.c_attn           | blocos.i.atencao.W_query/W_key/W_value    | split em 3 + .T   |
    | h.i.attn.c_proj           | blocos.i.atencao.out_proj                 | .T                |
    | h.i.mlp.c_fc / c_proj     | blocos.i.feed_forward.camadas.0 / .2      | .T                |
    | ln_f                      | norm_final                                | -                 |

    O GPT-2 não tem uma matriz de saída própria: reaproveita a de embedding
    dos tokens (weight tying), então `out_head` recebe uma cópia de `wte`.
    Os buffers `h.i.attn.bias` (máscara causal) são ignorados — o nosso
    modelo constrói a sua própria máscara.
    """
    p = _sem_prefixo(pesos_hf)

    wpe = p["wpe.weight"]
    if context_length > wpe.shape[0]:
        raise ValueError(f"context_length={context_length} > {wpe.shape[0]} posições do GPT-2")

    mapa: Dict[str, torch.Tensor] = {
        "embeddings.tok_emb.weight": p["wte.weight"],
        "embeddings.pos_emb.weight": wpe[:context_length],
        "norm_final.scale": p["ln_f.weight"],
        "norm_final.shift": p["ln_f.bias"],
        "out_head.weight": p["wte.weight"],
    }

    for i in range(n_layers):
        h, b = f"h.{i}.", f"blocos.{i}."
        q_w, k_w, v_w = torch.chunk(p[h + "attn.c_attn.weight"], 3, dim=-1)
        q_b, k_b, v_b = torch.chunk(p[h + "attn.c_attn.bias"], 3, dim=-1)
        mapa.update({
            b + "norm1.scale": p[h + "ln_1.weight"],
            b + "norm1.shift": p[h + "ln_1.bias"],
            b + "atencao.W_query.weight": q_w.T,
            b + "atencao.W_key.weight": k_w.T,
            b + "atencao.W_value.weight": v_w.T,
            b + "atencao.W_query.bias": q_b,
            b + "atencao.W_key.bias": k_b,
            b + "atencao.W_value.bias": v_b,
            b + "atencao.out_proj.weight": p[h + "attn.c_proj.weight"].T,
            b + "atencao.out_proj.bias": p[h + "attn.c_proj.bias"],
            b + "norm2.scale": p[h + "ln_2.weight"],
            b + "norm2.shift": p[h + "ln_2.bias"],
            b + "feed_forward.camadas.0.weight": p[h + "mlp.c_fc.weight"].T,
            b + "feed_forward.camadas.0.bias": p[h + "mlp.c_fc.bias"],
            b + "feed_forward.camadas.2.weight": p[h + "mlp.c_proj.weight"].T,
            b + "feed_forward.camadas.2.bias": p[h + "mlp.c_proj.bias"],
        })
    return mapa


# --------------------------------------------------------------------------- #
# 5. Cópia para o modelo
# --------------------------------------------------------------------------- #
@torch.no_grad()
def carregar_pesos_no_modelo(modelo: GPTModel, mapa: Dict[str, torch.Tensor]) -> GPTModel:
    """
    Copia os tensores de `mapa` para os parâmetros de `modelo`.

    Exige correspondência exata: todo parâmetro do modelo precisa receber um
    peso, todo peso precisa ter um parâmetro de destino e os shapes precisam
    coincidir (o equivalente ao `assign` com checagem do livro).
    """
    parametros = dict(modelo.named_parameters())
    sem_peso = sorted(set(parametros) - set(mapa))
    sem_destino = sorted(set(mapa) - set(parametros))
    if sem_peso or sem_destino:
        raise ValueError(
            f"mapeamento incompleto: parâmetros sem peso={sem_peso[:5]}, "
            f"pesos sem destino={sem_destino[:5]}"
        )
    for nome, tensor in mapa.items():
        destino = parametros[nome]
        if destino.shape != tensor.shape:
            raise ValueError(
                f"shape incompatível em {nome}: modelo {tuple(destino.shape)}, "
                f"pesos {tuple(tensor.shape)}"
            )
        destino.copy_(tensor.to(dtype=destino.dtype, device=destino.device))
    return modelo


def carregar_pesos_gpt2(
    modelo: GPTModel,
    tamanho: str = "124M",
    caminho: Optional[pathlib.Path] = None,
    verbose: bool = True,
) -> GPTModel:
    """
    Carrega os pesos oficiais do GPT-2 `tamanho` em `modelo` e o devolve.

    A compatibilidade da arquitetura é verificada antes do download; se
    `caminho` for informado, usa esse arquivo `.safetensors` local.
    """
    problemas = problemas_de_compatibilidade(modelo, tamanho)
    if problemas:
        raise ValueError(
            f"modelo incompatível com o GPT-2 {tamanho}: " + "; ".join(problemas)
            + ". Crie o modelo com config_gpt2()."
        )
    caminho = pathlib.Path(caminho) if caminho else baixar_pesos_gpt2(tamanho, verbose=verbose)
    pesos_hf = ler_safetensors(caminho)
    mapa = mapear_pesos_gpt2(pesos_hf, modelo.n_layers, modelo.context_length)
    return carregar_pesos_no_modelo(modelo, mapa)


def carregar_gpt2_pretreinado(
    tamanho: str = "124M",
    context_length: int = 1024,
    drop_rate: float = 0.0,
    seed: int = 123,
    caminho: Optional[pathlib.Path] = None,
    verbose: bool = True,
) -> GPTModel:
    """Atalho: cria o GPTModel do GPT-2 e já carrega os pesos pré-treinados."""
    modelo = criar_modelo_gpt2(tamanho, context_length, drop_rate, seed)
    return carregar_pesos_gpt2(modelo, tamanho, caminho=caminho, verbose=verbose)


# --------------------------------------------------------------------------- #
# Inspeção
# --------------------------------------------------------------------------- #
def resumo_mapeamento(
    pesos_hf: Dict[str, torch.Tensor], modelo: GPTModel, bloco: int = 0
) -> List[Tuple[str, Tuple[int, ...], str, Tuple[int, ...], str]]:
    """
    Linhas (nome OpenAI, shape OpenAI, nome GPTModel, shape GPTModel, ajuste)
    para as camadas de entrada/saída e para um bloco Transformer — usado nos
    experimentos para mostrar o mapeamento.
    """
    p = _sem_prefixo(pesos_hf)
    params = dict(modelo.named_parameters())
    h, b = f"h.{bloco}.", f"blocos.{bloco}."
    pares = [
        ("wte.weight", "embeddings.tok_emb.weight", "-"),
        ("wpe.weight", "embeddings.pos_emb.weight", "recorte [:ctx]"),
        (h + "ln_1.weight", b + "norm1.scale", "-"),
        (h + "attn.c_attn.weight", b + "atencao.W_query/W_key/W_value.weight", "split em 3 + .T"),
        (h + "attn.c_attn.bias", b + "atencao.W_query/W_key/W_value.bias", "split em 3"),
        (h + "attn.c_proj.weight", b + "atencao.out_proj.weight", ".T"),
        (h + "mlp.c_fc.weight", b + "feed_forward.camadas.0.weight", ".T"),
        (h + "mlp.c_proj.weight", b + "feed_forward.camadas.2.weight", ".T"),
        ("ln_f.weight", "norm_final.scale", "-"),
        ("wte.weight", "out_head.weight", "weight tying"),
    ]
    linhas = []
    for nome_hf, nome_nosso, ajuste in pares:
        destino = nome_nosso.replace("W_query/W_key/W_value", "W_query")
        linhas.append((
            nome_hf, tuple(p[nome_hf].shape), nome_nosso,
            tuple(params[destino].shape), ajuste,
        ))
    return linhas


def diferenca_maxima(a: nn.Module, b: nn.Module) -> float:
    """Maior diferença absoluta entre os parâmetros homônimos de dois modelos."""
    pb = dict(b.named_parameters())
    return max(
        float((pa - pb[nome]).abs().max()) for nome, pa in a.named_parameters()
    )

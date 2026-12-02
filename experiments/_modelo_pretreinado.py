"""
Ponte entre o bloco de classificação (João, Entregáveis 3/4) e o bloco de
pesos pré-treinados (Laura, Entregável 2) — mesmo padrão de
`_modelos_para_geracao.py` na Sprint 4.

A adaptação para classificação (`src/classificacao.py`) não depende de o
modelo ter pesos pré-treinados ou aleatórios: ela só espera um `GPTModel` já
construído. `obter_modelo_pretreinado()` tenta usar os pesos reais do GPT-2
assim que `src/pretrained.py` existir; enquanto isso, cai para um `GPTModel`
com pesos aleatórios na mesma configuração, para que os experimentos e testes
de classificação não fiquem bloqueados esperando o módulo da Laura.
"""

from __future__ import annotations

from typing import Optional

from src.transformer import GPTModel

CONFIG_PADRAO = dict(
    vocab_size=50257,
    context_length=128,
    emb_dim=64,
    n_layers=2,
    num_heads=2,
    drop_rate=0.1,
    qkv_bias=False,
)


def obter_modelo_pretreinado(
    config: Optional[dict] = None,
    tamanho: str = "124M",
    seed: int = 123,
) -> GPTModel:
    """
    Devolve um `GPTModel` pronto para fine-tuning.

    Usa `src.pretrained.carregar_pesos_gpt2` se esse módulo já existir;
    senão, devolve o modelo com pesos aleatórios na mesma configuração — o
    congelamento de camadas e o treino de classificação funcionam de
    qualquer forma, só a qualidade final do classificador depende de os
    pesos serem mesmo pré-treinados.
    """
    config = dict(CONFIG_PADRAO if config is None else config)

    try:
        from src.pretrained import carregar_pesos_gpt2
    except ImportError:
        return GPTModel(seed=seed, **config)

    modelo = GPTModel(seed=seed, **config)
    try:
        return carregar_pesos_gpt2(modelo, tamanho=tamanho)
    except Exception as erro:  # pragma: no cover
        print(f"[aviso] não foi possível carregar pesos pré-treinados ({erro}); "
              "usando pesos aleatórios.")
        return modelo

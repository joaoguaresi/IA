"""
Preparação comum aos experimentos 23 e 24: um classificador de spam treinado.

Os dois experimentos (fine-tuning e avaliação) precisam do mesmo modelo
adaptado e treinado, para que a avaliação do 24 incida sobre exatamente o
resultado do treino mostrado no 23 — mesmo papel que `_treino_demo.py` tem
para os experimentos 21/22 da Sprint 5.
"""

from __future__ import annotations

from typing import Tuple

import torch

from _modelo_pretreinado import obter_modelo_pretreinado
from src.bpe import obter_tokenizador_bpe
from src.classificacao import (
    adaptar_para_classificacao,
    baixar_dataset_spam,
    balancear_dataset_spam,
    calcular_acuracia_loader,
    carregar_exemplos_spam,
    classificar_texto,
    criar_dataloaders_spam,
    dividir_dataset_spam,
    treinar_classificador,
)
from src.transformer import GPTModel

# Configuração reduzida: igual em espírito à da Sprint 5 (`_treino_demo.py`) —
# as proporções da arquitetura são as do livro, só a escala é menor para caber
# em tempo razoável numa CPU.
CONFIG_DEMO = dict(
    vocab_size=50257,
    context_length=64,
    emb_dim=64,
    n_layers=2,
    num_heads=2,
    drop_rate=0.1,
    qkv_bias=False,
)

TREINO = dict(
    num_epocas=10,
    batch_size=8,
    taxa_aprendizado=5e-4,
    weight_decay=0.1,
    camadas_treinaveis=2,
    freq_avaliacao=20,
    lotes_avaliacao=5,
    seed=123,
)

TEXTOS_EXEMPLO = (
    "Parabéns! Você ganhou um prêmio em dinheiro, ligue AGORA para receber",
    "Oi, vamos marcar aquele café na sexta à tarde?",
)


def preparar_dados(tokenizador, config: dict = CONFIG_DEMO, treino: dict = TREINO) -> dict:
    """Baixa, balanceia, divide e organiza em lotes o SMS Spam Collection."""
    caminho = baixar_dataset_spam()
    exemplos = carregar_exemplos_spam(caminho)
    balanceado = balancear_dataset_spam(exemplos, seed=treino["seed"])
    conjunto_treino, conjunto_val, conjunto_teste = dividir_dataset_spam(
        balanceado, seed=treino["seed"]
    )

    pad_token_id = tokenizador.encode("<|endoftext|>")[0]
    train_loader, val_loader, test_loader, max_length = criar_dataloaders_spam(
        conjunto_treino, conjunto_val, conjunto_teste, tokenizador, pad_token_id,
        context_length=config["context_length"], batch_size=treino["batch_size"],
    )
    return {
        "exemplos": exemplos,
        "balanceado": balanceado,
        "conjunto_treino": conjunto_treino,
        "conjunto_val": conjunto_val,
        "conjunto_teste": conjunto_teste,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "max_length": max_length,
        "pad_token_id": pad_token_id,
    }


def modelo_novo(config: dict = CONFIG_DEMO, seed: int = 123) -> GPTModel:
    """GPT na configuração reduzida (pesos pré-treinados se disponíveis, senão aleatórios)."""
    return obter_modelo_pretreinado(config, seed=seed)


def treinar_demo(verbose: bool = True) -> Tuple[GPTModel, torch.optim.Optimizer, dict]:
    """
    Prepara os dados, adapta o modelo para classificação e treina.

    Devolve `(modelo, otimizador, historico)`; `historico` traz as perdas e
    acurácias registradas, mais as previsões de `TEXTOS_EXEMPLO` antes e
    depois do fine-tuning, para tornar visível a diferença qualitativa.
    """
    tokenizador = obter_tokenizador_bpe()
    dados = preparar_dados(tokenizador)

    torch.manual_seed(TREINO["seed"])
    modelo = adaptar_para_classificacao(
        modelo_novo(seed=TREINO["seed"]),
        num_classes=2,
        camadas_treinaveis=TREINO["camadas_treinaveis"],
    )

    amostras_antes = {
        texto: classificar_texto(
            texto, modelo, tokenizador, dados["max_length"], dados["pad_token_id"]
        )
        for texto in TEXTOS_EXEMPLO
    }
    acc_inicial_val = calcular_acuracia_loader(dados["val_loader"], modelo)

    otimizador = torch.optim.AdamW(
        (p for p in modelo.parameters() if p.requires_grad),
        lr=TREINO["taxa_aprendizado"], weight_decay=TREINO["weight_decay"],
    )
    perdas_treino, perdas_val, acc_treino, acc_val, exemplos_vistos = treinar_classificador(
        modelo, dados["train_loader"], dados["val_loader"], otimizador, None,
        TREINO["num_epocas"], TREINO["freq_avaliacao"], TREINO["lotes_avaliacao"],
        seed=TREINO["seed"],
    )

    amostras_depois = {
        texto: classificar_texto(
            texto, modelo, tokenizador, dados["max_length"], dados["pad_token_id"]
        )
        for texto in TEXTOS_EXEMPLO
    }

    historico = {
        "perdas_treino": perdas_treino,
        "perdas_val": perdas_val,
        "acc_treino": acc_treino,
        "acc_val": acc_val,
        "exemplos_vistos": exemplos_vistos,
        "acc_inicial_val": acc_inicial_val,
        "amostras_antes": amostras_antes,
        "amostras_depois": amostras_depois,
        "tokenizador": tokenizador,
        **dados,
    }
    if verbose:
        print(f"treino concluído: {TREINO['num_epocas']} épocas, "
              f"acurácia de validação {acc_inicial_val:.1%} -> {acc_val[-1]:.1%}")
    return modelo, otimizador, historico

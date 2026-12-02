"""
Experimento 23 — Fine-tuning para classificação (Entregável 3).

Baixa o SMS Spam Collection, balanceia e divide em treino/validação/teste,
organiza em lotes com padding, adapta um GPTModel (congelando quase tudo) e
treina o classificador resultante, acompanhando perda e acurácia.
"""

import time

import torch
from _comum import salvar_figura, subtitulo, tabela, titulo
from _classificacao_demo import CONFIG_DEMO, TEXTOS_EXEMPLO, TREINO, treinar_demo

from src.classificacao import parametros_treinaveis, plotar_curvas_classificacao
from src.transformer import memoria_em_mb


def main() -> None:
    titulo("EXPERIMENTO 23 — FINE-TUNING PARA CLASSIFICAÇÃO")

    subtitulo("23.1 Configuração")
    tabela(
        ["parâmetro", "valor"],
        [[k, v] for k, v in CONFIG_DEMO.items()] + [[k, v] for k, v in TREINO.items()],
    )

    subtitulo("23.2 Dataset, balanceamento e treino")
    inicio = time.perf_counter()
    modelo, otimizador, historico = treinar_demo(verbose=False)
    segundos = time.perf_counter() - inicio

    n_exemplos = len(historico["exemplos"])
    n_spam = sum(1 for r, _ in historico["exemplos"] if r == 1)
    n_balanceado = len(historico["balanceado"])
    tabela(
        ["conjunto", "mensagens", "spam", "ham"],
        [
            ["original", n_exemplos, n_spam, n_exemplos - n_spam],
            ["balanceado (undersampling)", n_balanceado, n_balanceado // 2, n_balanceado // 2],
            ["treino", len(historico["conjunto_treino"]), "-", "-"],
            ["validação", len(historico["conjunto_val"]), "-", "-"],
            ["teste", len(historico["conjunto_teste"]), "-", "-"],
        ],
    )
    print(f"max_length escolhido (capado pelo context_length={CONFIG_DEMO['context_length']}): "
          f"{historico['max_length']}")
    print(f"tempo de treino .......... {segundos:.1f} s")

    subtitulo("23.3 Congelamento de camadas")
    total = sum(p.numel() for p in modelo.parameters())
    treinaveis = parametros_treinaveis(modelo)
    tabela(
        ["grandeza", "valor"],
        [
            ["parâmetros totais", f"{total:,}"],
            ["parâmetros treináveis", f"{treinaveis:,}"],
            ["fração treinável", f"{treinaveis / total:.1%}"],
            ["memória do modelo (float32)", f"{memoria_em_mb(modelo):.2f} MB"],
        ],
    )
    print("congelado: embeddings + todos os TransformerBlocks, exceto o(s) "
          f"{TREINO['camadas_treinaveis']} último(s); treinável: LayerNorm final + nova out_head.")

    subtitulo("23.4 Evolução da perda e da acurácia por época")
    linhas = [
        [i + 1, f"{pt:.4f}", f"{pv:.4f}"]
        for i, (pt, pv) in enumerate(zip(historico["perdas_treino"], historico["perdas_val"]))
    ]
    tabela(["avaliação", "perda treino", "perda val"], linhas)
    linhas = [
        [i + 1, f"{at:.1%}", f"{av:.1%}"]
        for i, (at, av) in enumerate(zip(historico["acc_treino"], historico["acc_val"]))
    ]
    tabela(["época", "acurácia treino", "acurácia validação"], linhas)

    fig = plotar_curvas_classificacao(
        historico["exemplos_vistos"], historico["perdas_treino"], historico["perdas_val"],
        historico["acc_treino"], historico["acc_val"],
    )
    salvar_figura(fig, "exp23_classificacao_spam.png")

    subtitulo("23.5 Antes vs. depois do fine-tuning")
    print(f"acurácia de validação antes do treino (cabeça recém-criada, ainda aleatória): "
          f"{historico['acc_inicial_val']:.1%}")
    print(f"acurácia de validação após {TREINO['num_epocas']} épocas: "
          f"{historico['acc_val'][-1]:.1%}")
    tabela(
        ["mensagem", "antes", "depois"],
        [
            [texto[:48] + ("..." if len(texto) > 48 else ""),
             historico["amostras_antes"][texto], historico["amostras_depois"][texto]]
            for texto in TEXTOS_EXEMPLO
        ],
    )
    print("a cabeça de classificação começa sem nenhuma noção de spam/ham (pesos "
          "aleatórios, acurácia próxima de 50%); o fine-tuning ajusta só a nova "
          "camada de saída e o último bloco, sem retreinar o modelo inteiro.")


if __name__ == "__main__":
    main()

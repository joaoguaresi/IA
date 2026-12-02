"""
Experimento 24 — Avaliação do modelo de classificação (Entregável 4).

Avalia, sobre o conjunto de TESTE (que não participou nem do treino, nem das
decisões tomadas durante ele), o classificador de spam do exp23: acurácia,
precisão, revocação e F1 — e compara com a mesma arquitetura antes de
qualquer fine-tuning, isolando o efeito do treino do efeito da arquitetura.
"""

import torch
from _comum import subtitulo, tabela, titulo
from _classificacao_demo import CONFIG_DEMO, TREINO, modelo_novo, preparar_dados, treinar_demo

from src.bpe import obter_tokenizador_bpe
from src.classificacao import adaptar_para_classificacao, avaliar_classificador


def main() -> None:
    titulo("EXPERIMENTO 24 — AVALIAÇÃO DO MODELO DE CLASSIFICAÇÃO")

    subtitulo("24.1 Modelo treinado (exp23) avaliado no conjunto de teste")
    modelo, _, historico = treinar_demo(verbose=False)
    metricas_depois = avaliar_classificador(modelo, historico["test_loader"])
    tabela(
        ["métrica", "valor"],
        [[nome, f"{valor:.1%}"] for nome, valor in metricas_depois.items()],
    )

    subtitulo("24.2 Linha de base: mesma arquitetura, sem fine-tuning")
    # mesma configuração e mesma semente da preparação de dados do exp23, mas um
    # modelo adaptado que NUNCA passou pelo loop de treino — isolando o que vem
    # do fine-tuning do que já viria "de graça" da arquitetura/dados pré-treinados.
    torch.manual_seed(TREINO["seed"])
    modelo_base = adaptar_para_classificacao(
        modelo_novo(seed=TREINO["seed"]), num_classes=2,
        camadas_treinaveis=TREINO["camadas_treinaveis"],
    )
    metricas_antes = avaliar_classificador(modelo_base, historico["test_loader"])

    tabela(
        ["métrica", "antes do fine-tuning", "depois do fine-tuning"],
        [
            [nome, f"{metricas_antes[nome]:.1%}", f"{metricas_depois[nome]:.1%}"]
            for nome in ("acuracia", "precisao", "revocacao", "f1")
        ],
    )
    print("com a cabeça de classificação recém-criada (pesos aleatórios), o modelo "
          "não tem nenhuma base para decidir spam/ham alem do acaso — acurácia "
          "perto de 50% no conjunto balanceado; o fine-tuning é o que de fato "
          "ensina a tarefa, ajustando só a nova camada de saída e o último bloco.")

    subtitulo("24.3 Discussão: acurácia sozinha é suficiente?")
    precisao, revocacao = metricas_depois["precisao"], metricas_depois["revocacao"]
    print(f"precisão {precisao:.1%} / revocação {revocacao:.1%}: "
          + ("o modelo erra mais marcando ham como spam (falsos positivos) do que "
             "deixando spam passar (falsos negativos)." if precisao < revocacao else
             "o modelo erra mais deixando spam passar (falsos negativos) do que "
             "marcando ham como spam (falsos positivos)." if revocacao < precisao else
             "os dois tipos de erro aparecem em proporções parecidas."))
    print("acurácia sozinha esconde essa diferença: num dataset desbalanceado (como "
          "o original, 87% ham) um classificador que sempre prevê 'ham' teria "
          "acurácia alta e revocação zero — por isso o conjunto foi balanceado "
          "(seção 24.1 do exp23) e por isso precisão/revocação/F1 complementam a "
          "acurácia nesta avaliação.")


if __name__ == "__main__":
    main()

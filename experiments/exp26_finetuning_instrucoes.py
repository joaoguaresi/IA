"""
Experimento 26 — Fine-tuning para seguir instruções (Entregável 5).

Parte do GPT-2 124M pré-treinado (experimento 25), prepara o dataset de
instruções do Capítulo 7 (formatação Alpaca, divisão, lotes com padding e
máscara -100), treina com `treinar_modelo` da Sprint 5 e compara as
respostas antes e depois do fine-tuning.

Tempo: o treino percorre os 935 exemplos de treino uma vez (1 época, 116
passos); numa CPU comum leva da ordem de 10-20 minutos (bem menos com GPU).
Para um teste rápido, reduza `n_treino` em TREINO.
"""

import time

import torch
from _comum import salvar_figura, subtitulo, tabela, titulo

from src.bpe import obter_tokenizador_bpe
from src.instrucoes import (
    avaliar_respostas,
    baixar_dataset_instrucoes,
    carregar_dataset_instrucoes,
    collate_instrucoes,
    criar_dataloaders_instrucoes,
    dividir_dataset_instrucoes,
    estatisticas_de_comprimento,
    formatar_entrada,
    formatar_exemplo_completo,
    fracao_de_alvos_ignorados,
)
from src.pretrained import carregar_gpt2_pretreinado
from src.treino import calcular_perda_loader, plotar_perdas, treinar_modelo

TREINO = dict(
    tamanho="124M",
    num_epocas=1,
    batch_size=8,
    taxa_aprendizado=5e-5,
    weight_decay=0.1,
    allowed_max_length=256,
    freq_avaliacao=20,
    lotes_avaliacao=5,
    n_treino=None,            # None = todos os exemplos de treino
    n_respostas=10,           # exemplos de teste usados na comparação de respostas
    max_novos_tokens=50,
    seed=123,
)


def _cortar(texto: str, n: int = 60) -> str:
    texto = texto.replace("\n", " ")
    return texto if len(texto) <= n else texto[: n - 3] + "..."


def main() -> None:
    titulo("EXPERIMENTO 26 — FINE-TUNING PARA SEGUIR INSTRUÇÕES")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizador = obter_tokenizador_bpe()

    subtitulo("26.1 Configuração")
    tabela(["parâmetro", "valor"], [[k, v] for k, v in TREINO.items()])

    subtitulo("26.2 Dataset de instruções")
    dados = carregar_dataset_instrucoes(baixar_dataset_instrucoes())
    com_input = sum(1 for e in dados if e["input"])
    tabela(
        ["grandeza", "valor"],
        [["exemplos", len(dados)], ["com campo input", com_input],
         ["sem campo input", len(dados) - com_input]],
    )
    exemplo_com = next(e for e in dados if e["input"])
    exemplo_sem = next(e for e in dados if not e["input"])
    print("\n[exemplo formatado, com input]")
    print(formatar_exemplo_completo(exemplo_com))
    print("\n[exemplo formatado, sem input]")
    print(formatar_exemplo_completo(exemplo_sem))

    subtitulo("26.3 Divisão e comprimento em tokens")
    treino, teste, validacao = dividir_dataset_instrucoes(dados)
    if TREINO["n_treino"] is not None:
        treino = treino[: TREINO["n_treino"]]
    linhas = []
    for nome, conjunto in (("treino", treino), ("validação", validacao), ("teste", teste)):
        est = estatisticas_de_comprimento(conjunto, tokenizador)
        linhas.append([nome, len(conjunto), est["min"], f"{est['media']:.1f}", est["max"]])
    tabela(["conjunto", "exemplos", "tokens mín", "tokens média", "tokens máx"], linhas)

    subtitulo("26.4 Lotes: padding com 50256 e máscara -100")
    entradas, alvos = collate_instrucoes([[0, 1, 2, 3, 4], [5, 6], [7, 8, 9]])
    print("lote de exemplo: [0, 1, 2, 3, 4], [5, 6], [7, 8, 9]")
    print("entradas:\n", entradas)
    print("alvos:\n", alvos)

    train_loader, val_loader, test_loader = criar_dataloaders_instrucoes(
        treino, validacao, teste, tokenizador,
        batch_size=TREINO["batch_size"],
        allowed_max_length=TREINO["allowed_max_length"],
        seed=TREINO["seed"],
    )
    linhas = []
    for nome, loader in (("treino", train_loader), ("validação", val_loader), ("teste", test_loader)):
        larguras = [x.shape[1] for x, _ in loader]
        ignorados = [fracao_de_alvos_ignorados(y) for _, y in loader]
        linhas.append([nome, len(loader), min(larguras), max(larguras),
                       f"{sum(ignorados) / len(ignorados):.1%}"])
    tabela(["loader", "lotes", "largura mín", "largura máx", "alvos ignorados (média)"], linhas)

    subtitulo("26.5 Modelo de partida: GPT-2 pré-treinado")
    modelo = carregar_gpt2_pretreinado(TREINO["tamanho"], seed=TREINO["seed"]).to(device)
    exemplos_resposta = teste[: TREINO["n_respostas"]]
    with torch.no_grad():
        perda_val_antes = calcular_perda_loader(val_loader, modelo, device)
        perda_teste_antes = calcular_perda_loader(test_loader, modelo, device)
    antes = avaliar_respostas(
        modelo, tokenizador, exemplos_resposta, TREINO["max_novos_tokens"], device
    )

    subtitulo("26.6 Treinamento (treinar_modelo da Sprint 5)")
    otimizador = torch.optim.AdamW(
        modelo.parameters(), lr=TREINO["taxa_aprendizado"],
        weight_decay=TREINO["weight_decay"],
    )
    inicio = time.perf_counter()
    perdas_treino, perdas_val, tokens_vistos, _ = treinar_modelo(
        modelo, train_loader, val_loader, otimizador, device,
        num_epocas=TREINO["num_epocas"],
        freq_avaliacao=TREINO["freq_avaliacao"],
        lotes_avaliacao=TREINO["lotes_avaliacao"],
        contexto_inicial=formatar_entrada(validacao[0]),
        tokenizador=tokenizador,
        seed=TREINO["seed"],
    )
    segundos = time.perf_counter() - inicio
    passos = len(train_loader) * TREINO["num_epocas"]
    print(f"passos de otimização ...... {passos}")
    print(f"tokens vistos ............. {tokens_vistos[-1] if tokens_vistos else 0:,}")
    print(f"tempo de treino ........... {segundos / 60:.1f} min ({segundos / passos:.2f} s/passo)")
    tabela(
        ["avaliação", "passo", "tokens vistos", "perda treino", "perda val"],
        [
            [i + 1, i * TREINO["freq_avaliacao"], f"{tok:,}", f"{pt:.3f}", f"{pv:.3f}"]
            for i, (tok, pt, pv) in enumerate(zip(tokens_vistos, perdas_treino, perdas_val))
        ],
    )
    epocas = torch.linspace(0, TREINO["num_epocas"], len(perdas_treino)).tolist()
    fig = plotar_perdas(epocas, tokens_vistos, perdas_treino, perdas_val)
    salvar_figura(fig, "exp26_perdas_instrucoes.png")

    subtitulo("26.7 Antes vs. depois do fine-tuning")
    with torch.no_grad():
        perda_val_depois = calcular_perda_loader(val_loader, modelo, device)
        perda_teste_depois = calcular_perda_loader(test_loader, modelo, device)
    depois = avaliar_respostas(
        modelo, tokenizador, exemplos_resposta, TREINO["max_novos_tokens"], device
    )
    tabela(
        ["métrica", "antes", "depois"],
        [
            ["perda validação", f"{perda_val_antes:.3f}", f"{perda_val_depois:.3f}"],
            ["perda teste", f"{perda_teste_antes:.3f}", f"{perda_teste_depois:.3f}"],
            [f"F1 de palavras médio ({len(exemplos_resposta)} exemplos de teste)",
             f"{antes['f1_medio']:.2f}", f"{depois['f1_medio']:.2f}"],
            ["respostas idênticas à referência",
             f"{antes['exatas']:.0%}", f"{depois['exatas']:.0%}"],
        ],
    )

    for i, exemplo in enumerate(exemplos_resposta[:3]):
        print(f"\n[teste {i + 1}] {exemplo['instruction']}"
              + (f" | input: {exemplo['input']}" if exemplo["input"] else ""))
        tabela(
            ["", "resposta", "F1"],
            [
                ["referência", _cortar(exemplo["output"], 90), "-"],
                ["antes", _cortar(antes["respostas"][i], 90), f"{antes['f1'][i]:.2f}"],
                ["depois", _cortar(depois["respostas"][i], 90), f"{depois['f1'][i]:.2f}"],
            ],
        )


if __name__ == "__main__":
    main()

"""
Experimento 25 — Pesos pré-treinados do GPT-2 (Entregável 2).

Baixa os pesos oficiais do GPT-2 124M, mapeia-os para o GPTModel do projeto
e compara o mesmo modelo com pesos aleatórios e com pesos pré-treinados:
próximo token, texto gerado e perda/perplexidade sobre o corpus.

Na primeira execução baixa ~550 MB para checkpoints/gpt2/124M/ (ignorado
pelo git); nas seguintes usa o arquivo local.
"""

import time

import torch
from _comum import subtitulo, tabela, titulo

from src.bpe import obter_tokenizador_bpe
from src.dados import carregar_texto, nome_do_corpus
from src.dataset import create_dataloader_v1
from src.geracao import distribuicao_do_proximo_token, gerar_texto, texto_para_ids
from src.pretrained import (
    baixar_pesos_gpt2,
    config_gpt2,
    carregar_pesos_no_modelo,
    criar_modelo_gpt2,
    diferenca_maxima,
    ler_safetensors,
    mapear_pesos_gpt2,
    problemas_de_compatibilidade,
    resumo_mapeamento,
)
from src.transformer import GPTModel, memoria_em_mb
from src.treino import calcular_perda_loader, perplexidade

TAMANHO = "124M"
CONTEXTO = 256          # janela usada na avaliação da perda (≤ 1024)
PROMPTS = ("Every effort moves you", "The capital of France is")
SEED = 123


@torch.no_grad()
def main() -> None:
    titulo("EXPERIMENTO 25 — PESOS PRÉ-TREINADOS DO GPT-2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizador = obter_tokenizador_bpe()

    subtitulo("25.1 Configuração do GPT-2 no GPTModel")
    config = config_gpt2(TAMANHO)
    tabela(["parâmetro", "valor"], [[k, v] for k, v in config.items()])
    aleatorio = criar_modelo_gpt2(TAMANHO, seed=SEED).to(device).eval()
    total = sum(p.numel() for p in aleatorio.parameters())
    sem_out_head = total - aleatorio.out_head.weight.numel()
    tabela(
        ["grandeza", "valor"],
        [
            ["parâmetros do GPTModel", f"{total:,}"],
            ["parâmetros sem out_head (weight tying do GPT-2)", f"{sem_out_head:,}"],
            ["memória (float32)", f"{memoria_em_mb(aleatorio):.1f} MB"],
        ],
    )

    subtitulo("25.2 Download e leitura do arquivo safetensors")
    inicio = time.perf_counter()
    caminho = baixar_pesos_gpt2(TAMANHO)
    segundos_download = time.perf_counter() - inicio
    inicio = time.perf_counter()
    pesos_hf = ler_safetensors(caminho)
    segundos_leitura = time.perf_counter() - inicio
    tabela(
        ["grandeza", "valor"],
        [
            ["arquivo", caminho.name],
            ["tamanho", f"{caminho.stat().st_size / 1024**2:.1f} MB"],
            ["tensores no arquivo", len(pesos_hf)],
            ["elementos no arquivo", f"{sum(t.numel() for t in pesos_hf.values()):,}"],
            ["download (0 s = já estava em cache)", f"{segundos_download:.1f} s"],
            ["leitura", f"{segundos_leitura:.1f} s"],
        ],
    )

    subtitulo("25.3 Mapeamento OpenAI -> GPTModel (bloco 0)")
    pretreinado = criar_modelo_gpt2(TAMANHO, seed=SEED)
    tabela(
        ["nome OpenAI", "shape", "nome GPTModel", "shape", "ajuste"],
        [[a, tuple(b), c, tuple(d), e] for a, b, c, d, e in resumo_mapeamento(pesos_hf, pretreinado)],
    )
    mapa = mapear_pesos_gpt2(pesos_hf, pretreinado.n_layers, pretreinado.context_length)
    carregar_pesos_no_modelo(pretreinado, mapa)
    pretreinado.to(device).eval()

    subtitulo("25.4 Conferência da cópia")
    p = dict(pretreinado.named_parameters())
    q, _, v = torch.chunk(pesos_hf["h.0.attn.c_attn.weight"], 3, dim=-1)
    tabela(
        ["verificação", "resultado"],
        [
            ["parâmetros preenchidos / total", f"{len(mapa)} / {len(p)}"],
            ["max |W_query(bloco 0) - c_attn[:, :768].T|",
             f"{float((p['blocos.0.atencao.W_query.weight'].cpu() - q.T).abs().max()):.1e}"],
            ["max |W_value(bloco 0) - c_attn[:, 1536:].T|",
             f"{float((p['blocos.0.atencao.W_value.weight'].cpu() - v.T).abs().max()):.1e}"],
            ["out_head == tok_emb (weight tying)",
             bool(torch.equal(p["out_head.weight"], p["embeddings.tok_emb.weight"]))],
            ["max |pesos pré-treinados - aleatórios|", f"{diferenca_maxima(pretreinado, aleatorio):.3f}"],
        ],
    )
    pequeno = dict(vocab_size=50257, context_length=64, emb_dim=64, n_layers=2,
                   num_heads=2, drop_rate=0.1, qkv_bias=False)
    print("compatibilidade da config reduzida dos demos com o GPT-2 124M:",
          "; ".join(problemas_de_compatibilidade(GPTModel(**pequeno), TAMANHO)))

    subtitulo("25.5 Próximo token: aleatório vs. pré-treinado")
    for prompt in PROMPTS:
        idx = texto_para_ids(prompt, tokenizador, device=device)
        linhas = []
        for nome, modelo in (("aleatório", aleatorio), ("pré-treinado", pretreinado)):
            probs = distribuicao_do_proximo_token(modelo(idx)[:, -1, :], temperatura=1.0)[0]
            top = torch.topk(probs, 5)
            linhas.append([nome] + [
                f"{tokenizador.decode([int(i)])!r} {float(pr):.3f}"
                for pr, i in zip(top.values, top.indices)
            ])
        print(f'prompt: "{prompt}"')
        tabela(["pesos", "top-1", "top-2", "top-3", "top-4", "top-5"], linhas)

    subtitulo("25.6 Texto gerado (25 tokens)")
    linhas = []
    for prompt in PROMPTS:
        for nome, modelo in (("aleatório", aleatorio), ("pré-treinado", pretreinado)):
            for estrategia, kwargs in (
                ("greedy", dict(temperatura=0.0)),
                ("T=1.5, top-k=50", dict(temperatura=1.5, top_k=50, seed=SEED)),
            ):
                texto = gerar_texto(
                    modelo, tokenizador, prompt, max_novos_tokens=25,
                    context_size=modelo.context_length, device=device, **kwargs,
                )
                linhas.append([nome, estrategia, texto.replace("\n", " ")])
    tabela(["pesos", "estratégia", "texto"], linhas)

    subtitulo(f"25.7 Perda e perplexidade em {nome_do_corpus()} (janelas de {CONTEXTO} tokens)")
    loader = create_dataloader_v1(
        carregar_texto(), tokenizador, batch_size=2, max_length=CONTEXTO,
        stride=CONTEXTO, shuffle=False, drop_last=False,
    )
    linhas = []
    for nome, modelo in (("aleatório", aleatorio), ("pré-treinado", pretreinado)):
        perda = calcular_perda_loader(loader, modelo, device)
        linhas.append([nome, f"{perda:.3f}", f"{perplexidade(perda):,.1f}"])
    tabela(["pesos", "perda (cross-entropy)", "perplexidade"], linhas)
    print(f"referência: perda de um chute uniforme = ln(50257) = "
          f"{torch.log(torch.tensor(50257.0)):.3f}")


if __name__ == "__main__":
    main()

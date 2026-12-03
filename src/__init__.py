"""
Projeto LLM — Sprints 2 a 6.

Fluxo implementado:

    Texto -> Tokenização -> Tokens -> Token IDs -> Sequências (entrada, alvo)
          -> Token Embeddings -> Positional Embeddings -> Lote        (Sprint 2)
          -> Self-Attention -> Causal Attention -> Multi-Head Attention (Sprint 3)
          -> N x TransformerBlock -> LayerNorm final -> logits          (Sprint 4)
          -> geração autoregressiva de texto                            (Sprint 4)
          -> cross-entropy loss / perplexity -> loop de treinamento     (Sprint 5)
          -> salvamento e carregamento dos pesos                       (Sprint 5)
          -> fine-tuning para classificação (spam/ham)                 (Sprint 6)

Uso típico:

    from src import GPTModel, gerar_texto, obter_tokenizador_bpe

    tokenizador = obter_tokenizador_bpe()

    modelo = GPTModel(vocab_size=tokenizador.n_vocab, context_length=256,
                      emb_dim=768, n_layers=12, num_heads=12)

    logits = modelo(entradas)             # entradas: (8, 256) -> (8, 256, 50257)

    texto_gerado = gerar_texto(modelo, tokenizador, prompt="Era uma vez",
                               max_novos_tokens=20, context_size=256)

Requer: torch e tiktoken.
"""

from .attention import (
    CausalAttention,
    MultiHeadAttention,
    MultiHeadAttentionWrapper,
    SelfAttention_v1,
    SelfAttention_v2,
    attention_scores_simples,
    context_vector_passo_a_passo,
    entropia_dos_pesos,
    numero_de_parametros,
    scaled_dot_product_attention,
    self_attention_simples,
)
from .bpe import BPETokenizerSimples, TiktokenTokenizer, obter_tokenizador_bpe
from .classificacao import (
    SpamDataset,
    adaptar_para_classificacao,
    avaliar_classificador,
    baixar_dataset_spam,
    balancear_dataset_spam,
    calcular_acuracia_loader,
    calcular_perda_lote_classificacao,
    calcular_perda_loader_classificacao,
    carregar_exemplos_spam,
    classificar_texto,
    criar_dataloaders_spam,
    dividir_dataset_spam,
    logits_do_ultimo_token,
    parametros_treinaveis,
    plotar_curvas_classificacao,
    treinar_classificador,
)
from .checkpoint import (
    carregar_checkpoint,
    carregar_modelo,
    config_do_modelo,
    mesmos_pesos,
    restaurar_otimizador,
    resumir_checkpoint,
    salvar_checkpoint,
    tamanho_do_arquivo_mb,
)
from .geracao import (
    aplicar_temperatura,
    aplicar_top_k,
    distribuicao_do_proximo_token,
    entropia_da_distribuicao,
    gerar,
    gerar_passo_a_passo,
    gerar_texto,
    gerar_texto_greedy,
    ids_para_texto,
    taxa_de_repeticao,
    texto_para_ids,
    tokens_para_cobrir,
)
from .dataset import (
    GPTDatasetV1,
    create_dataloader_v1,
    criar_pares_janela_deslizante,
    numero_de_amostras,
)
from .embeddings import GPTEmbedding, comparar_posicoes, embedding_de_token, tamanho_em_mb
from .instrucoes import (
    DatasetInstrucoes,
    avaliar_respostas,
    baixar_dataset_instrucoes,
    carregar_dataset_instrucoes,
    collate_instrucoes,
    criar_dataloaders_instrucoes,
    dividir_dataset_instrucoes,
    estatisticas_de_comprimento,
    extrair_resposta,
    f1_de_palavras,
    formatar_entrada,
    formatar_exemplo_completo,
    fracao_de_alvos_ignorados,
    gerar_resposta,
)
from .pipeline import ResultadoPipeline, executar_pipeline
from .pretrained import (
    baixar_pesos_gpt2,
    caminho_pesos_gpt2,
    carregar_gpt2_pretreinado,
    carregar_pesos_gpt2,
    carregar_pesos_no_modelo,
    config_gpt2,
    criar_modelo_gpt2,
    diferenca_maxima,
    ler_safetensors,
    mapear_pesos_gpt2,
    problemas_de_compatibilidade,
    resumo_mapeamento,
)
from .tokenizer import (
    TOKEN_DESCONHECIDO,
    TOKEN_FIM_DE_TEXTO,
    SimpleTokenizerV1,
    SimpleTokenizerV2,
    construir_vocabulario,
    destokenizar,
    inverter_vocabulario,
    juntar_textos,
    tokenizar,
)
from .transformer import (
    GELU,
    FeedForward,
    GPTModel,
    LayerNorm,
    TransformerBlock,
    memoria_em_mb,
    parametros_por_componente,
)
from .treino import (
    avaliar_modelo,
    calcular_perda_lote,
    calcular_perda_loader,
    gerar_e_imprimir_amostra,
    perplexidade,
    plotar_perdas,
    treinar_modelo,
)

__all__ = [
    # tokenização e vocabulário
    "tokenizar",
    "destokenizar",
    "construir_vocabulario",
    "inverter_vocabulario",
    "juntar_textos",
    "SimpleTokenizerV1",
    "SimpleTokenizerV2",
    "TOKEN_FIM_DE_TEXTO",
    "TOKEN_DESCONHECIDO",
    # BPE
    "obter_tokenizador_bpe",
    "TiktokenTokenizer",
    "BPETokenizerSimples",
    # sequências e lotes
    "criar_pares_janela_deslizante",
    "numero_de_amostras",
    "GPTDatasetV1",
    "create_dataloader_v1",
    # embeddings
    "GPTEmbedding",
    "embedding_de_token",
    "comparar_posicoes",
    "tamanho_em_mb",
    # pipeline
    "executar_pipeline",
    "ResultadoPipeline",
    # atenção (Sprint 3)
    "self_attention_simples",
    "attention_scores_simples",
    "context_vector_passo_a_passo",
    "scaled_dot_product_attention",
    "SelfAttention_v1",
    "SelfAttention_v2",
    "CausalAttention",
    "MultiHeadAttentionWrapper",
    "MultiHeadAttention",
    "entropia_dos_pesos",
    "numero_de_parametros",
    # geração de texto (Sprint 4)
    "gerar",
    "gerar_texto_greedy",
    "gerar_texto",
    "gerar_passo_a_passo",
    "texto_para_ids",
    "ids_para_texto",
    "aplicar_temperatura",
    "aplicar_top_k",
    "distribuicao_do_proximo_token",
    "entropia_da_distribuicao",
    "tokens_para_cobrir",
    "taxa_de_repeticao",
    # Transformer Block e modelo GPT (Sprint 4)
    "LayerNorm",
    "GELU",
    "FeedForward",
    "TransformerBlock",
    "GPTModel",
    "memoria_em_mb",
    "parametros_por_componente",
    # avaliação e treinamento (Sprint 5)
    "calcular_perda_lote",
    "calcular_perda_loader",
    "perplexidade",
    "avaliar_modelo",
    "gerar_e_imprimir_amostra",
    "treinar_modelo",
    "plotar_perdas",
    # salvamento e carregamento dos pesos (Sprint 5)
    "salvar_checkpoint",
    "carregar_checkpoint",
    "carregar_modelo",
    "restaurar_otimizador",
    "config_do_modelo",
    "resumir_checkpoint",
    "mesmos_pesos",
    "tamanho_do_arquivo_mb",
    # fine-tuning para classificação (Sprint 6)
    "baixar_dataset_spam",
    "carregar_exemplos_spam",
    "balancear_dataset_spam",
    "dividir_dataset_spam",
    "SpamDataset",
    "criar_dataloaders_spam",
    "adaptar_para_classificacao",
    "parametros_treinaveis",
    "logits_do_ultimo_token",
    "calcular_perda_lote_classificacao",
    "calcular_perda_loader_classificacao",
    "calcular_acuracia_loader",
    "avaliar_classificador",
    "treinar_classificador",
    "classificar_texto",
    "plotar_curvas_classificacao",
    # pesos pré-treinados do GPT-2 (Sprint 6)
    "config_gpt2",
    "criar_modelo_gpt2",
    "problemas_de_compatibilidade",
    "caminho_pesos_gpt2",
    "baixar_pesos_gpt2",
    "ler_safetensors",
    "mapear_pesos_gpt2",
    "carregar_pesos_no_modelo",
    "carregar_pesos_gpt2",
    "carregar_gpt2_pretreinado",
    "resumo_mapeamento",
    "diferenca_maxima",
    # fine-tuning para seguir instruções (Sprint 6)
    "baixar_dataset_instrucoes",
    "carregar_dataset_instrucoes",
    "formatar_entrada",
    "formatar_exemplo_completo",
    "dividir_dataset_instrucoes",
    "DatasetInstrucoes",
    "collate_instrucoes",
    "criar_dataloaders_instrucoes",
    "estatisticas_de_comprimento",
    "fracao_de_alvos_ignorados",
    "extrair_resposta",
    "gerar_resposta",
    "f1_de_palavras",
    "avaliar_respostas",
]

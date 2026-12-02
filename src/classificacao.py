"""
Sprint 6 — Fine-tuning para classificação (Entregáveis 3 e 4, João).

Corresponde à seção 6.* do Capítulo 6 (Fine-tuning for classification): em vez
de continuar treinando o GPTModel para prever o próximo token (Sprint 5), ele
é adaptado para uma tarefa de classificação de textos — aqui, decidir se uma
mensagem SMS é "spam" ou "ham" (não-spam).

Fluxo implementado:

    SMS Spam Collection (zip, UCI)
      -> baixar_dataset_spam / carregar_exemplos_spam   (download e leitura do .tsv)
      -> balancear_dataset_spam / dividir_dataset_spam   (undersampling + split 70/10/20)
      -> SpamDataset / criar_dataloaders_spam            (tokenização + padding + lotes)
      -> adaptar_para_classificacao(GPTModel)             (congela camadas, troca out_head)
      -> treinar_classificador                            (loop de treino, cross-entropy na última posição)
      -> calcular_acuracia_loader / avaliar_classificador  (acurácia, precisão, revocação, F1)

A ideia central do capítulo: um GPTModel treinado para prever o próximo token
(ou, nesta etapa, com pesos aleatórios — ver `experiments/_modelo_pretreinado.py`
para a ponte com os pesos pré-treinados da Laura) já aprendeu uma representação
útil da linguagem em `norm_final`; só é preciso reaproveitar essa representação
trocando a camada de saída e destravando poucos parâmetros para a nova tarefa,
em vez de treinar um classificador do zero.
"""

from __future__ import annotations

import csv
import io
import pathlib
import random
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

import requests
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PASTA_DADOS = pathlib.Path(__file__).resolve().parents[1] / "data"
ARQUIVO_SPAM = PASTA_DADOS / "sms_spam_collection.tsv"
URL_SPAM = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
NOME_NO_ZIP = "SMSSpamCollection"

ROTULOS = {"ham": 0, "spam": 1}  # 0 = não-spam, 1 = spam (classe positiva)


# --------------------------------------------------------------------------- #
# 1. Dataset: download, leitura, balanceamento e divisão (Entregável 3)
# --------------------------------------------------------------------------- #
def baixar_dataset_spam(
    caminho: pathlib.Path = ARQUIVO_SPAM,
    url: str = URL_SPAM,
) -> pathlib.Path:
    """
    Baixa o SMS Spam Collection (UCI) e extrai o arquivo `.tsv` em `data/`.

    Se `caminho` já existir, não baixa de novo (mesma lógica de cache de
    `src/dados.py` para o `the-verdict.txt`).
    """
    if caminho.exists():
        return caminho

    resposta = requests.get(url, timeout=30)
    resposta.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resposta.content)) as zf:
        conteudo = zf.read(NOME_NO_ZIP)

    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_bytes(conteudo)
    return caminho


def carregar_exemplos_spam(caminho: pathlib.Path = ARQUIVO_SPAM) -> List[Tuple[int, str]]:
    """
    Lê o `.tsv` (sem cabeçalho, colunas `rotulo\\ttexto`) e devolve uma lista
    de `(rotulo, texto)`, com `rotulo` já convertido para 0 (ham) ou 1 (spam).
    """
    exemplos: List[Tuple[int, str]] = []
    with open(caminho, encoding="utf-8") as arquivo:
        for linha in csv.reader(arquivo, delimiter="\t"):
            if len(linha) != 2:
                continue
            rotulo_str, texto = linha
            if rotulo_str not in ROTULOS:
                continue
            exemplos.append((ROTULOS[rotulo_str], texto))
    return exemplos


def balancear_dataset_spam(
    exemplos: Sequence[Tuple[int, str]],
    seed: int = 123,
) -> List[Tuple[int, str]]:
    """
    Undersampling da classe majoritária ("ham") para igualar a contagem de "spam".

    O dataset original tem ~87% ham / 13% spam (seção 6.2, "Preparing a
    balanced dataset"): sem balancear, um classificador poderia atingir ~87%
    de acurácia só prevendo "ham" sempre, sem aprender nada sobre spam. Com as
    duas classes do mesmo tamanho, a acurácia só sobe se o modelo de fato
    distinguir as classes.
    """
    rng = random.Random(seed)
    ham = [e for e in exemplos if e[0] == ROTULOS["ham"]]
    spam = [e for e in exemplos if e[0] == ROTULOS["spam"]]
    ham_amostrado = rng.sample(ham, len(spam))
    balanceado = ham_amostrado + spam
    rng.shuffle(balanceado)
    return balanceado


def dividir_dataset_spam(
    exemplos: Sequence[Tuple[int, str]],
    fracao_treino: float = 0.7,
    fracao_val: float = 0.1,
    seed: int = 123,
) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]], List[Tuple[int, str]]]:
    """
    Divide em treino/validação/teste (70/10/20 por padrão, seção 6.2).

    O embaralhamento usa `seed` para que a divisão seja reprodutível entre
    execuções — importante para poder comparar acurácia antes/depois do
    fine-tuning sobre exatamente o mesmo conjunto de teste.
    """
    embaralhado = list(exemplos)
    random.Random(seed).shuffle(embaralhado)

    n = len(embaralhado)
    corte_treino = int(n * fracao_treino)
    corte_val = corte_treino + int(n * fracao_val)
    return embaralhado[:corte_treino], embaralhado[corte_treino:corte_val], embaralhado[corte_val:]


# --------------------------------------------------------------------------- #
# 2. Tokenização, padding e lotes (Entregável 3)
# --------------------------------------------------------------------------- #
class SpamDataset(Dataset):
    """
    Cada mensagem é tokenizada e preenchida (`pad_token_id`) até `max_length`.

    Diferente da Sprint 2 (janela deslizante, para prever o próximo token),
    aqui cada exemplo é uma mensagem inteira associada a UM rótulo — por isso
    o padding, em vez da janela: mensagens têm comprimentos diferentes, mas o
    `DataLoader` precisa de tensores de mesma forma por lote.

    Se `max_length` não for informado, usa o comprimento da mensagem mais
    longa do próprio `exemplos` (seção 6.3). Mensagens mais longas que
    `max_length` são truncadas.
    """

    def __init__(
        self,
        exemplos: Sequence[Tuple[int, str]],
        tokenizador,
        pad_token_id: int,
        max_length: Optional[int] = None,
    ) -> None:
        self.rotulos = [rotulo for rotulo, _ in exemplos]
        tokenizados = [tokenizador.encode(texto) for _, texto in exemplos]

        self.max_length = max_length or max((len(ids) for ids in tokenizados), default=0)
        self.textos_ids = [
            torch.tensor(
                ids[: self.max_length] + [pad_token_id] * max(0, self.max_length - len(ids)),
                dtype=torch.long,
            )
            for ids in tokenizados
        ]

    def __len__(self) -> int:
        return len(self.textos_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.textos_ids[idx], torch.tensor(self.rotulos[idx], dtype=torch.long)


def criar_dataloaders_spam(
    treino: Sequence[Tuple[int, str]],
    val: Sequence[Tuple[int, str]],
    teste: Sequence[Tuple[int, str]],
    tokenizador,
    pad_token_id: int,
    context_length: Optional[int] = None,
    batch_size: int = 8,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """
    Monta os três `DataLoader` (treino/val/teste), todos com o MESMO `max_length`.

    `max_length` é calculado a partir do conjunto de treino (não do val/teste,
    que não deveriam influenciar nenhuma decisão tomada antes da avaliação) e,
    se `context_length` for informado, é limitado a esse valor — o
    `GPTEmbedding` (Sprint 2) não aceita sequências mais longas que o
    `context_length` do modelo. Val e teste reaproveitam esse `max_length`,
    truncando ou preenchendo conforme necessário, para que os três conjuntos
    fiquem no mesmo "formato" de entrada.

    Devolve `(train_loader, val_loader, test_loader, max_length)`.
    """
    ds_treino = SpamDataset(treino, tokenizador, pad_token_id)
    max_length = ds_treino.max_length
    if context_length is not None:
        max_length = min(max_length, context_length)
        ds_treino = SpamDataset(treino, tokenizador, pad_token_id, max_length=max_length)

    ds_val = SpamDataset(val, tokenizador, pad_token_id, max_length=max_length)
    ds_teste = SpamDataset(teste, tokenizador, pad_token_id, max_length=max_length)

    train_loader = DataLoader(ds_treino, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(ds_teste, batch_size=batch_size, shuffle=False, drop_last=False)
    return train_loader, val_loader, test_loader, max_length


# --------------------------------------------------------------------------- #
# 3. Adaptação do modelo: camada de saída e congelamento (Entregável 3)
# --------------------------------------------------------------------------- #
def adaptar_para_classificacao(
    modelo: nn.Module,
    num_classes: int = 2,
    camadas_treinaveis: int = 1,
) -> nn.Module:
    """
    Transforma um `GPTModel` de geração de texto em um classificador (seção 6.5).

    Três passos, nesta ordem:

    1. Congela TODOS os parâmetros (`requires_grad = False`) — o modelo já
       carrega, nos seus pesos, uma representação da linguagem (seja ela
       aleatória ainda ou pré-treinada); a ideia do fine-tuning é ajustar só
       uma pequena parte disso para a nova tarefa, não reaprender tudo.
    2. Troca `out_head` (Linear `emb_dim -> vocab_size`, usada para prever o
       próximo token) por uma nova camada Linear `emb_dim -> num_classes`.
       Uma camada recém-criada já nasce treinável (`requires_grad=True`).
    3. Destrava os últimos `camadas_treinaveis` `TransformerBlock`s e a
       `LayerNorm` final: são as camadas mais próximas da saída, logo as que
       mais precisam se ajustar à tarefa nova; as camadas iniciais continuam
       congeladas porque capturam estrutura mais genérica da linguagem.

    Modifica `modelo` em memória e também o devolve, para permitir
    encadeamento (`modelo = adaptar_para_classificacao(GPTModel(...))`).
    """
    for parametro in modelo.parameters():
        parametro.requires_grad = False

    modelo.out_head = nn.Linear(modelo.emb_dim, num_classes)
    modelo.num_classes = num_classes

    for bloco in modelo.blocos[-camadas_treinaveis:]:
        for parametro in bloco.parameters():
            parametro.requires_grad = True
    for parametro in modelo.norm_final.parameters():
        parametro.requires_grad = True

    return modelo


def parametros_treinaveis(modelo: nn.Module) -> int:
    """Quantos parâmetros ficaram treináveis após `adaptar_para_classificacao`."""
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# 4. Perda e acurácia na última posição (Entregável 3/4)
# --------------------------------------------------------------------------- #
def logits_do_ultimo_token(
    modelo: nn.Module,
    entradas: torch.Tensor,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Logits de classificação da ÚLTIMA posição de cada sequência (seção 6.4).

    Graças à máscara causal (Sprint 3), a última posição é a única que já
    "viu" a mensagem inteira — por isso só ela é usada para classificar, as
    demais posições são descartadas na hora da perda/predição (ainda que
    continuem participando do forward e do cálculo do gradiente).
    """
    if device is not None:
        entradas = entradas.to(device)
    logits = modelo(entradas)              # (batch, tokens, num_classes)
    return logits[:, -1, :]                # (batch, num_classes)


def calcular_perda_lote_classificacao(
    entradas: torch.Tensor,
    alvos: torch.Tensor,
    modelo: nn.Module,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Cross-entropy de um lote, usando só os logits da última posição."""
    logits_ultimo = logits_do_ultimo_token(modelo, entradas, device)
    if device is not None:
        alvos = alvos.to(device)
    return torch.nn.functional.cross_entropy(logits_ultimo, alvos)


def calcular_perda_loader_classificacao(
    loader: DataLoader,
    modelo: nn.Module,
    device: Optional[torch.device] = None,
    num_lotes: Optional[int] = None,
) -> float:
    """Perda média sobre um `DataLoader` (ou só os `num_lotes` primeiros lotes)."""
    if len(loader) == 0:
        return float("nan")
    total = min(num_lotes, len(loader)) if num_lotes is not None else len(loader)
    perda_acumulada = 0.0
    for i, (entradas, alvos) in enumerate(loader):
        if i >= total:
            break
        perda_acumulada += calcular_perda_lote_classificacao(entradas, alvos, modelo, device).item()
    return perda_acumulada / total


@torch.no_grad()
def calcular_acuracia_loader(
    loader: DataLoader,
    modelo: nn.Module,
    device: Optional[torch.device] = None,
    num_lotes: Optional[int] = None,
) -> float:
    """
    Fração de mensagens classificadas corretamente (seção 6.4, `calc_accuracy_loader`).

    A predição é o argmax dos logits da última posição — a classe que o
    modelo considera mais provável, sem nenhuma noção de probabilidade.
    """
    modelo.eval()
    if len(loader) == 0:
        return float("nan")
    total = min(num_lotes, len(loader)) if num_lotes is not None else len(loader)
    acertos, n_exemplos = 0, 0
    for i, (entradas, alvos) in enumerate(loader):
        if i >= total:
            break
        logits_ultimo = logits_do_ultimo_token(modelo, entradas, device)
        if device is not None:
            alvos = alvos.to(device)
        preditos = torch.argmax(logits_ultimo, dim=-1)
        acertos += int((preditos == alvos).sum())
        n_exemplos += alvos.numel()
    modelo.train()
    return acertos / n_exemplos if n_exemplos else float("nan")


@torch.no_grad()
def avaliar_classificador(
    modelo: nn.Module,
    loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """
    Métricas completas sobre TODO o `loader` (Entregável 4): acurácia,
    precisão, revocação e F1, com "spam" (rótulo 1) como classe positiva.

    Sem `scikit-learn` no projeto, a matriz de confusão é acumulada na mão —
    são só quatro contadores (`tp`/`fp`/`tn`/`fn`), a mesma definição usada
    por qualquer biblioteca:

        precisão  = tp / (tp + fp)   -> das mensagens marcadas spam, quantas eram
        revocação = tp / (tp + fn)   -> dos spams reais, quantos foram pegos
        F1        = média harmônica de precisão e revocação
    """
    modelo.eval()
    tp = fp = tn = fn = 0
    for entradas, alvos in loader:
        logits_ultimo = logits_do_ultimo_token(modelo, entradas, device)
        if device is not None:
            alvos = alvos.to(device)
        preditos = torch.argmax(logits_ultimo, dim=-1)
        tp += int(((preditos == 1) & (alvos == 1)).sum())
        fp += int(((preditos == 1) & (alvos == 0)).sum())
        tn += int(((preditos == 0) & (alvos == 0)).sum())
        fn += int(((preditos == 0) & (alvos == 1)).sum())
    modelo.train()

    total = tp + fp + tn + fn
    precisao = tp / (tp + fp) if (tp + fp) else 0.0
    revocacao = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precisao * revocacao / (precisao + revocacao) if (precisao + revocacao) else 0.0
    return {
        "acuracia": (tp + tn) / total if total else float("nan"),
        "precisao": precisao,
        "revocacao": revocacao,
        "f1": f1,
    }


# --------------------------------------------------------------------------- #
# 5. Treinamento do classificador (Entregável 3)
# --------------------------------------------------------------------------- #
def treinar_classificador(
    modelo: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    otimizador: torch.optim.Optimizer,
    device: Optional[torch.device],
    num_epocas: int,
    freq_avaliacao: int,
    lotes_avaliacao: int,
    seed: Optional[int] = None,
) -> Tuple[List[float], List[float], List[float], List[float], List[int]]:
    """
    Loop de treinamento do classificador (seção 6.6, `train_classifier_simple`).

    Estrutura idêntica à de `src/treino.py` (`treinar_modelo`, Sprint 5) —
    zero_grad -> perda -> backward -> otimizador.step() -- mas com duas
    diferenças que vêm direto da mudança de tarefa:

      * a perda é `calcular_perda_lote_classificacao` (cross-entropy só na
        última posição), não a perda token a token da geração;
      * não há amostra de texto a cada época (não se aplica a um
        classificador) — em vez disso, a acurácia de treino/validação é
        medida ao final de cada época, mais cara que a perda mas mais rara.

    Devolve `(perdas_treino, perdas_val, acc_treino_por_epoca,
    acc_val_por_epoca, exemplos_vistos)`, análogo ao retorno de
    `treinar_modelo` mas contando exemplos (mensagens) em vez de tokens.
    """
    if seed is not None:
        torch.manual_seed(seed)

    perdas_treino: List[float] = []
    perdas_val: List[float] = []
    acc_treino_por_epoca: List[float] = []
    acc_val_por_epoca: List[float] = []
    exemplos_vistos_hist: List[int] = []
    exemplos_vistos, passo_global = 0, -1

    for _ in range(num_epocas):
        modelo.train()
        for entradas, alvos in train_loader:
            otimizador.zero_grad()
            perda = calcular_perda_lote_classificacao(entradas, alvos, modelo, device)
            perda.backward()
            otimizador.step()
            exemplos_vistos += entradas.shape[0]
            passo_global += 1

            if passo_global % freq_avaliacao == 0:
                modelo.eval()
                p_treino = calcular_perda_loader_classificacao(
                    train_loader, modelo, device, lotes_avaliacao
                )
                p_val = calcular_perda_loader_classificacao(
                    val_loader, modelo, device, lotes_avaliacao
                )
                perdas_treino.append(p_treino)
                perdas_val.append(p_val)
                exemplos_vistos_hist.append(exemplos_vistos)
                modelo.train()

        acc_treino_por_epoca.append(
            calcular_acuracia_loader(train_loader, modelo, device, lotes_avaliacao)
        )
        acc_val_por_epoca.append(
            calcular_acuracia_loader(val_loader, modelo, device, lotes_avaliacao)
        )

    return perdas_treino, perdas_val, acc_treino_por_epoca, acc_val_por_epoca, exemplos_vistos_hist


# --------------------------------------------------------------------------- #
# Utilidades de análise
# --------------------------------------------------------------------------- #
def classificar_texto(
    texto: str,
    modelo: nn.Module,
    tokenizador,
    max_length: int,
    pad_token_id: int,
    device: Optional[torch.device] = None,
) -> str:
    """Classifica UMA mensagem como "spam" ou "ham" (inferência de ponta a ponta)."""
    ids = tokenizador.encode(texto)[:max_length]
    ids = ids + [pad_token_id] * max(0, max_length - len(ids))
    entrada = torch.tensor([ids], dtype=torch.long)
    logits_ultimo = logits_do_ultimo_token(modelo, entrada, device)
    predito = int(torch.argmax(logits_ultimo, dim=-1).item())
    return "spam" if predito == 1 else "ham"


def plotar_curvas_classificacao(
    exemplos_vistos: Sequence[int],
    perdas_treino: Sequence[float],
    perdas_val: Sequence[float],
    acc_treino_por_epoca: Sequence[float],
    acc_val_por_epoca: Sequence[float],
):
    """
    Duas curvas lado a lado (Figuras 6.13/6.16 do livro): perda por exemplos
    vistos e acurácia por época. Mesma convenção de `src/treino.py`
    (`plotar_perdas`): não chama `plt.show()`, devolve a `Figure`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, (ax_perda, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))

    ax_perda.plot(exemplos_vistos, perdas_treino, color="#1C5D86", linewidth=2, label="Perda de treino")
    ax_perda.plot(exemplos_vistos, perdas_val, color="#9A5312", linewidth=2, linestyle="-.",
                  label="Perda de validação")
    ax_perda.set_xlabel("Exemplos vistos")
    ax_perda.set_ylabel("Perda (cross-entropy)")
    ax_perda.legend(loc="upper right", frameon=False)
    ax_perda.spines[["top", "right"]].set_visible(False)
    ax_perda.grid(alpha=0.25, linewidth=0.7)

    epocas = range(1, len(acc_treino_por_epoca) + 1)
    ax_acc.plot(epocas, [a * 100 for a in acc_treino_por_epoca], color="#1C5D86", linewidth=2,
                marker="o", label="Acurácia de treino")
    ax_acc.plot(epocas, [a * 100 for a in acc_val_por_epoca], color="#9A5312", linewidth=2,
                linestyle="-.", marker="o", label="Acurácia de validação")
    ax_acc.set_xlabel("Épocas")
    ax_acc.set_ylabel("Acurácia (%)")
    ax_acc.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_acc.legend(loc="lower right", frameon=False)
    ax_acc.spines[["top", "right"]].set_visible(False)
    ax_acc.grid(alpha=0.25, linewidth=0.7)

    fig.tight_layout()
    return fig

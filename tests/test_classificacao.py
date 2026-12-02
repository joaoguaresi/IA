"""Testes do fine-tuning para classificação (Sprint 6, Entregáveis 3 e 4)."""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from src.bpe import obter_tokenizador_bpe  # noqa: E402
from src.classificacao import (  # noqa: E402
    SpamDataset,
    adaptar_para_classificacao,
    avaliar_classificador,
    balancear_dataset_spam,
    calcular_acuracia_loader,
    calcular_perda_lote_classificacao,
    classificar_texto,
    criar_dataloaders_spam,
    dividir_dataset_spam,
    logits_do_ultimo_token,
    parametros_treinaveis,
    treinar_classificador,
)
from src.transformer import GPTModel

CONFIG = dict(
    vocab_size=40, context_length=8, emb_dim=16,
    n_layers=2, num_heads=2, drop_rate=0.0, qkv_bias=False,
)


def modelo_pequeno(seed: int = 123) -> GPTModel:
    return GPTModel(seed=seed, **CONFIG)


class ModeloEcoPrimeiroToken(nn.Module):
    """Prediz a classe = primeiro token da sequência (determinístico, p/ testes)."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, n = idx.shape
        saida = torch.full((b, n, self.num_classes), -10.0)
        for i in range(b):
            classe = int(idx[i, 0]) % self.num_classes
            saida[i, :, classe] = 10.0
        return saida


class TestBalancearDividirDataset(unittest.TestCase):
    def setUp(self):
        self.exemplos = [(0, f"ham {i}") for i in range(80)] + [(1, f"spam {i}") for i in range(20)]

    def test_balancear_iguala_as_classes(self):
        balanceado = balancear_dataset_spam(self.exemplos, seed=1)
        n_ham = sum(1 for r, _ in balanceado if r == 0)
        n_spam = sum(1 for r, _ in balanceado if r == 1)
        self.assertEqual(n_ham, n_spam)
        self.assertEqual(n_spam, 20)

    def test_dividir_respeita_as_fracoes(self):
        treino, val, teste = dividir_dataset_spam(self.exemplos, fracao_treino=0.7, fracao_val=0.1, seed=1)
        self.assertEqual(len(treino), 70)
        self.assertEqual(len(val), 10)
        self.assertEqual(len(teste), 20)
        self.assertEqual(len(treino) + len(val) + len(teste), len(self.exemplos))

    def test_mesma_seed_reproduz_a_divisao(self):
        a = dividir_dataset_spam(self.exemplos, seed=7)
        b = dividir_dataset_spam(self.exemplos, seed=7)
        self.assertEqual(a, b)


class TestSpamDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizador = obter_tokenizador_bpe()
        cls.pad_id = cls.tokenizador.encode("<|endoftext|>")[0]

    def test_preenche_ate_o_maior_texto(self):
        exemplos = [(0, "oi"), (1, "mensagem um pouco mais longa aqui")]
        ds = SpamDataset(exemplos, self.tokenizador, self.pad_id)
        for ids, _ in ds:
            self.assertEqual(ids.shape[0], ds.max_length)

    def test_trunca_quando_max_length_e_menor(self):
        exemplos = [(0, "uma mensagem razoavelmente longa para ser truncada")]
        ds = SpamDataset(exemplos, self.tokenizador, self.pad_id, max_length=3)
        ids, rotulo = ds[0]
        self.assertEqual(ids.shape[0], 3)
        self.assertEqual(int(rotulo), 0)

    def test_dataloaders_compartilham_o_mesmo_max_length(self):
        treino = [(0, "mensagem de treino bem longa para definir o max_length")]
        val = [(1, "val")]
        teste = [(0, "teste")]
        train_loader, val_loader, test_loader, max_length = criar_dataloaders_spam(
            treino, val, teste, self.tokenizador, self.pad_id, batch_size=1,
        )
        for loader in (train_loader, val_loader, test_loader):
            entradas, _ = next(iter(loader))
            self.assertEqual(entradas.shape[1], max_length)

    def test_context_length_limita_o_max_length(self):
        treino = [(0, "uma mensagem bem mais longa do que o contexto permitido para o modelo")]
        _, _, _, max_length = criar_dataloaders_spam(
            treino, treino, treino, self.tokenizador, self.pad_id,
            context_length=4, batch_size=1,
        )
        self.assertEqual(max_length, 4)


class TestAdaptarParaClassificacao(unittest.TestCase):
    def test_congela_tudo_exceto_cabeca_ultimo_bloco_e_norm_final(self):
        modelo = modelo_pequeno()
        total_antes = sum(p.numel() for p in modelo.parameters())
        modelo = adaptar_para_classificacao(modelo, num_classes=2, camadas_treinaveis=1)

        self.assertFalse(modelo.embeddings.tok_emb.weight.requires_grad)
        self.assertFalse(modelo.blocos[0].feed_forward.camadas[0].weight.requires_grad)
        self.assertTrue(modelo.blocos[-1].feed_forward.camadas[0].weight.requires_grad)
        self.assertTrue(modelo.norm_final.scale.requires_grad)
        self.assertTrue(modelo.out_head.weight.requires_grad)
        self.assertEqual(modelo.out_head.out_features, 2)

        treinaveis = parametros_treinaveis(modelo)
        self.assertGreater(treinaveis, 0)
        self.assertLess(treinaveis, total_antes)

    def test_saida_tem_formato_de_classificacao(self):
        modelo = adaptar_para_classificacao(modelo_pequeno(), num_classes=2)
        entrada = torch.randint(0, CONFIG["vocab_size"], (3, 5))
        logits_ultimo = logits_do_ultimo_token(modelo, entrada)
        self.assertEqual(tuple(logits_ultimo.shape), (3, 2))


class TestPerdaEAcuracia(unittest.TestCase):
    def setUp(self):
        self.modelo = ModeloEcoPrimeiroToken(num_classes=2)

    def test_perda_baixa_quando_previsao_bate_com_alvo(self):
        entradas = torch.tensor([[0, 1, 1], [1, 1, 1]])
        alvos = torch.tensor([0, 1])  # classe = primeiro token -> previsão correta
        perda = calcular_perda_lote_classificacao(entradas, alvos, self.modelo)
        self.assertLess(float(perda), 0.01)

    def test_perda_alta_quando_previsao_erra(self):
        entradas = torch.tensor([[0, 1, 1]])
        alvos = torch.tensor([1])  # modelo prevê 0, alvo é 1
        perda = calcular_perda_lote_classificacao(entradas, alvos, self.modelo)
        self.assertGreater(float(perda), 5.0)

    def test_calcular_acuracia_loader(self):
        entradas = torch.tensor([[0, 9], [1, 9], [0, 9], [1, 9]])
        alvos = torch.tensor([0, 1, 1, 1])  # 3 de 4 acertam (primeiro token == alvo)
        loader = DataLoader(TensorDataset(entradas, alvos), batch_size=2)
        self.assertAlmostEqual(calcular_acuracia_loader(loader, self.modelo), 0.75)

    def test_avaliar_classificador_bate_com_matriz_de_confusao_manual(self):
        # previsto = primeiro token; tp=1 fp=1 tn=1 fn=1
        entradas = torch.tensor([[1, 9], [1, 9], [0, 9], [0, 9]])
        alvos = torch.tensor([1, 0, 0, 1])
        loader = DataLoader(TensorDataset(entradas, alvos), batch_size=4)
        metricas = avaliar_classificador(self.modelo, loader)
        self.assertAlmostEqual(metricas["acuracia"], 0.5)
        self.assertAlmostEqual(metricas["precisao"], 0.5)
        self.assertAlmostEqual(metricas["revocacao"], 0.5)
        self.assertAlmostEqual(metricas["f1"], 0.5)


class TestTreinarClassificador(unittest.TestCase):
    def test_acuracia_melhora_em_uma_tarefa_separavel(self):
        torch.manual_seed(0)
        # tarefa artificial e fácil: rótulo = token na posição 0 (0 ou 1)
        entradas = torch.randint(2, CONFIG["vocab_size"], (40, CONFIG["context_length"]))
        rotulos = torch.randint(0, 2, (40,))
        entradas[:, 0] = rotulos
        loader = DataLoader(TensorDataset(entradas, rotulos), batch_size=8, shuffle=True)

        modelo = adaptar_para_classificacao(modelo_pequeno(), num_classes=2, camadas_treinaveis=2)
        otimizador = torch.optim.AdamW(
            (p for p in modelo.parameters() if p.requires_grad), lr=5e-3,
        )

        acc_inicial = calcular_acuracia_loader(loader, modelo)
        _, _, acc_treino, _, exemplos_vistos = treinar_classificador(
            modelo, loader, loader, otimizador, device=None,
            num_epocas=8, freq_avaliacao=2, lotes_avaliacao=len(loader), seed=0,
        )
        acc_final = calcular_acuracia_loader(loader, modelo)

        self.assertGreater(acc_final, acc_inicial)
        self.assertEqual(len(acc_treino), 8)  # uma medida por época
        self.assertTrue(all(b > a for a, b in zip(exemplos_vistos, exemplos_vistos[1:])))


class TestClassificarTexto(unittest.TestCase):
    def test_devolve_spam_ou_ham(self):
        tokenizador = obter_tokenizador_bpe()
        pad_id = tokenizador.encode("<|endoftext|>")[0]
        modelo = adaptar_para_classificacao(
            GPTModel(vocab_size=tokenizador.n_vocab, context_length=16, emb_dim=16,
                      n_layers=1, num_heads=2, drop_rate=0.0),
            num_classes=2,
        )
        resultado = classificar_texto(
            "promoção imperdível, clique agora", modelo, tokenizador,
            max_length=16, pad_token_id=pad_id,
        )
        self.assertIn(resultado, ("spam", "ham"))


if __name__ == "__main__":
    unittest.main()

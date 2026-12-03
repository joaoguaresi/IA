"""Testes do fine-tuning para seguir instruções (Sprint 6, Entregável 5)."""

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.instrucoes import (  # noqa: E402
    DatasetInstrucoes,
    IGNORE_INDEX,
    PAD_TOKEN_ID,
    avaliar_respostas,
    baixar_dataset_instrucoes,
    carregar_dataset_instrucoes,
    collate_instrucoes,
    criar_dataloaders_instrucoes,
    dividir_dataset_instrucoes,
    extrair_resposta,
    f1_de_palavras,
    formatar_entrada,
    formatar_exemplo_completo,
    fracao_de_alvos_ignorados,
    gerar_resposta,
)
from src.transformer import GPTModel  # noqa: E402
from src.treino import calcular_perda_lote  # noqa: E402


class TokenizadorCaracteres:
    """Um token por caractere (código < 256), suficiente para os testes."""

    def encode(self, texto):
        return [ord(c) % 256 for c in texto]

    def decode(self, ids):
        return "".join(chr(int(i)) if int(i) < 256 else "<|endoftext|>" for i in ids)


COM_INPUT = {"instruction": "Translate to French.", "input": "cat", "output": "chat"}
SEM_INPUT = {"instruction": "Name a color.", "input": "", "output": "Blue."}


def dados_falsos(n):
    return [{"instruction": f"Repeat {i}.", "input": "", "output": str(i)} for i in range(n)]


class TestFormatacao(unittest.TestCase):
    def test_com_e_sem_input(self):
        com = formatar_entrada(COM_INPUT)
        self.assertTrue(com.startswith("Below is an instruction"))
        self.assertIn("### Instruction:\nTranslate to French.", com)
        self.assertIn("### Input:\ncat", com)
        self.assertNotIn("### Input:", formatar_entrada(SEM_INPUT))

    def test_exemplo_completo_termina_na_resposta(self):
        texto = formatar_exemplo_completo(COM_INPUT)
        self.assertTrue(texto.startswith(formatar_entrada(COM_INPUT)))
        self.assertTrue(texto.endswith("\n\n### Response:\nchat"))


class TestDadosEDivisao(unittest.TestCase):
    def test_divisao_do_livro(self):
        treino, teste, val = dividir_dataset_instrucoes(dados_falsos(1100))
        self.assertEqual((len(treino), len(teste), len(val)), (935, 110, 55))
        self.assertEqual(treino[0]["output"], "0")          # ordem preservada

    def test_divisao_embaralhada_e_reprodutivel(self):
        a = dividir_dataset_instrucoes(dados_falsos(100), embaralhar=True, seed=1)
        b = dividir_dataset_instrucoes(dados_falsos(100), embaralhar=True, seed=1)
        self.assertEqual(a, b)
        self.assertEqual(sum(len(x) for x in a), 100)
        with self.assertRaises(ValueError):
            dividir_dataset_instrucoes(dados_falsos(10), frac_treino=0.9, frac_teste=0.2)

    def test_carregar_e_cache_do_download(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho = pathlib.Path(pasta) / "instr.json"
            caminho.write_text(json.dumps([COM_INPUT, SEM_INPUT]), encoding="utf-8")
            # arquivo já existe: não tenta baixar (a URL é inválida de propósito)
            self.assertEqual(baixar_dataset_instrucoes(caminho, url="http://invalido"), caminho)
            self.assertEqual(carregar_dataset_instrucoes(caminho), [COM_INPUT, SEM_INPUT])
            caminho.write_text(json.dumps([{"instruction": "x"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                carregar_dataset_instrucoes(caminho)


class TestCollate(unittest.TestCase):
    def test_exemplo_do_livro(self):
        entradas, alvos = collate_instrucoes([[0, 1, 2, 3, 4], [5, 6], [7, 8, 9]])
        p, i = PAD_TOKEN_ID, IGNORE_INDEX
        self.assertTrue(torch.equal(entradas, torch.tensor(
            [[0, 1, 2, 3, 4], [5, 6, p, p, p], [7, 8, 9, p, p]])))
        self.assertTrue(torch.equal(alvos, torch.tensor(
            [[1, 2, 3, 4, p], [6, p, i, i, i], [8, 9, p, i, i]])))
        self.assertAlmostEqual(fracao_de_alvos_ignorados(alvos), 5 / 15)

    def test_allowed_max_length(self):
        entradas, alvos = collate_instrucoes([[1] * 10, [2] * 3], allowed_max_length=4)
        self.assertEqual(entradas.shape, (2, 4))
        self.assertEqual(alvos.shape, (2, 4))
        with self.assertRaises(ValueError):
            collate_instrucoes([])

    def test_perda_ignora_as_posicoes_mascaradas(self):
        modelo = GPTModel(vocab_size=50257, context_length=16, emb_dim=8, n_layers=1,
                          num_heads=1, drop_rate=0.0).eval()
        entradas, alvos = collate_instrucoes([[0, 1, 2, 3, 4], [5, 6]])
        with torch.no_grad():
            perda = calcular_perda_lote(entradas, alvos, modelo)
            logits = modelo(entradas)
            validos = alvos != IGNORE_INDEX
            esperada = F.cross_entropy(logits[validos], alvos[validos])
        self.assertAlmostEqual(float(perda), float(esperada), places=5)


class TestDataLoaders(unittest.TestCase):
    def test_lotes(self):
        tok = TokenizadorCaracteres()
        dados = dados_falsos(20)
        self.assertEqual(DatasetInstrucoes(dados, tok)[3],
                         tok.encode(formatar_exemplo_completo(dados[3])))
        treino, val, teste = criar_dataloaders_instrucoes(
            dados[:10], dados[10:15], dados[15:], tok, batch_size=4, allowed_max_length=50
        )
        self.assertEqual(len(treino), 2)                      # drop_last no treino
        self.assertEqual(len(val), 2)                         # 4 + 1 na validação
        for x, y in treino:
            self.assertEqual(x.shape, y.shape)
            self.assertLessEqual(x.shape[1], 50)


class TestRespostas(unittest.TestCase):
    def test_extrair_resposta(self):
        prompt = formatar_entrada(SEM_INPUT) + "\n\n### Response:\n"
        self.assertEqual(extrair_resposta(prompt + " Blue.<|endoftext|>", prompt), "Blue.")
        self.assertEqual(extrair_resposta("### Response:\nRed", "outro prompt"), "Red")

    def test_f1_de_palavras(self):
        self.assertEqual(f1_de_palavras("Jane Austen.", "jane austen"), 1.0)
        self.assertEqual(f1_de_palavras("abc", "xyz"), 0.0)
        self.assertAlmostEqual(f1_de_palavras("the sky is blue", "blue"), 0.4)
        self.assertEqual(f1_de_palavras("", ""), 1.0)

    def test_gerar_e_avaliar(self):
        tok = TokenizadorCaracteres()
        modelo = GPTModel(vocab_size=50257, context_length=256, emb_dim=8, n_layers=1,
                          num_heads=1, drop_rate=0.0)
        resposta = gerar_resposta(modelo, tok, SEM_INPUT, max_novos_tokens=5)
        self.assertIsInstance(resposta, str)
        self.assertFalse(modelo.training)
        resultado = avaliar_respostas(modelo, tok, [SEM_INPUT, COM_INPUT], max_novos_tokens=3)
        self.assertEqual(len(resultado["respostas"]), 2)
        self.assertTrue(0.0 <= resultado["f1_medio"] <= 1.0)


if __name__ == "__main__":
    unittest.main()

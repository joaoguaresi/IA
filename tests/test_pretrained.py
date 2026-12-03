"""Testes do carregamento dos pesos do GPT-2 (Sprint 6, Entregável 2).

Nenhum teste baixa nada: os pesos "do GPT-2" são gerados aleatoriamente num
modelo pequeno, gravados num `.safetensors` temporário e comparados com uma
implementação de referência do forward do GPT-2 escrita direto sobre os
tensores no formato da OpenAI.
"""

import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src import pretrained  # noqa: E402
from src.pretrained import (  # noqa: E402
    carregar_pesos_gpt2,
    carregar_pesos_no_modelo,
    config_gpt2,
    ler_safetensors,
    mapear_pesos_gpt2,
    problemas_de_compatibilidade,
)
from src.transformer import GPTModel  # noqa: E402

VOCAB, EMB, CAMADAS, CABECAS, POSICOES = 50257, 16, 2, 2, 32


def pesos_falsos_gpt2(seed: int = 0) -> dict:
    """Tensores com os nomes e shapes do GPT-2 (Conv1D = entrada x saída)."""
    g = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=g) * 0.1

    p = {"wte.weight": r(VOCAB, EMB), "wpe.weight": r(POSICOES, EMB),
         "ln_f.weight": 1 + r(EMB), "ln_f.bias": r(EMB)}
    for i in range(CAMADAS):
        h = f"h.{i}."
        p.update({
            h + "ln_1.weight": 1 + r(EMB), h + "ln_1.bias": r(EMB),
            h + "attn.c_attn.weight": r(EMB, 3 * EMB), h + "attn.c_attn.bias": r(3 * EMB),
            h + "attn.c_proj.weight": r(EMB, EMB), h + "attn.c_proj.bias": r(EMB),
            h + "ln_2.weight": 1 + r(EMB), h + "ln_2.bias": r(EMB),
            h + "mlp.c_fc.weight": r(EMB, 4 * EMB), h + "mlp.c_fc.bias": r(4 * EMB),
            h + "mlp.c_proj.weight": r(4 * EMB, EMB), h + "mlp.c_proj.bias": r(EMB),
            h + "attn.bias": torch.tril(torch.ones(1, 1, POSICOES, POSICOES)),
        })
    return p


def escrever_safetensors(tensores: dict, caminho: pathlib.Path) -> None:
    """Escritor mínimo do formato safetensors (só float32), para os testes."""
    cabecalho, blocos, offset = {}, [], 0
    for nome, t in tensores.items():
        dados = t.contiguous().to(torch.float32).numpy().tobytes()
        cabecalho[nome] = {"dtype": "F32", "shape": list(t.shape),
                           "data_offsets": [offset, offset + len(dados)]}
        blocos.append(dados)
        offset += len(dados)
    cabecalho["__metadata__"] = {"format": "pt"}
    texto = json.dumps(cabecalho).encode("utf-8")
    with open(caminho, "wb") as arquivo:
        arquivo.write(struct.pack("<Q", len(texto)))
        arquivo.write(texto)
        for dados in blocos:
            arquivo.write(dados)


def forward_referencia_gpt2(p: dict, ids: torch.Tensor) -> torch.Tensor:
    """Forward do GPT-2 escrito direto sobre os pesos no formato da OpenAI."""
    _, n = ids.shape
    x = p["wte.weight"][ids] + p["wpe.weight"][:n]
    d = EMB // CABECAS
    mascara = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    for i in range(CAMADAS):
        h = f"h.{i}."
        a = F.layer_norm(x, (EMB,), p[h + "ln_1.weight"], p[h + "ln_1.bias"], eps=1e-5)
        q, k, v = (a @ p[h + "attn.c_attn.weight"] + p[h + "attn.c_attn.bias"]).split(EMB, dim=-1)
        q, k, v = (t.view(*t.shape[:2], CABECAS, d).transpose(1, 2) for t in (q, k, v))
        pesos = (q @ k.transpose(-2, -1) / math.sqrt(d)).masked_fill(mascara, float("-inf"))
        a = (pesos.softmax(-1) @ v).transpose(1, 2).reshape(*x.shape)
        x = x + a @ p[h + "attn.c_proj.weight"] + p[h + "attn.c_proj.bias"]
        m = F.layer_norm(x, (EMB,), p[h + "ln_2.weight"], p[h + "ln_2.bias"], eps=1e-5)
        m = F.gelu(m @ p[h + "mlp.c_fc.weight"] + p[h + "mlp.c_fc.bias"], approximate="tanh")
        x = x + m @ p[h + "mlp.c_proj.weight"] + p[h + "mlp.c_proj.bias"]
    x = F.layer_norm(x, (EMB,), p["ln_f.weight"], p["ln_f.bias"], eps=1e-5)
    return x @ p["wte.weight"].T


def modelo_compativel(context_length: int = POSICOES, qkv_bias: bool = True) -> GPTModel:
    return GPTModel(vocab_size=VOCAB, context_length=context_length, emb_dim=EMB,
                    n_layers=CAMADAS, num_heads=CABECAS, drop_rate=0.0,
                    qkv_bias=qkv_bias, seed=7)


class TestConfigGPT2(unittest.TestCase):
    def test_config_124m(self):
        c = config_gpt2("124M")
        self.assertEqual((c["emb_dim"], c["n_layers"], c["num_heads"]), (768, 12, 12))
        self.assertEqual((c["vocab_size"], c["context_length"]), (50257, 1024))
        self.assertTrue(c["qkv_bias"])

    def test_tamanhos_e_contexto_invalidos(self):
        with self.assertRaises(ValueError):
            config_gpt2("7B")
        with self.assertRaises(ValueError):
            config_gpt2("124M", context_length=2048)
        self.assertEqual(config_gpt2("355M", context_length=256)["context_length"], 256)

    def test_problemas_de_compatibilidade(self):
        pequeno = GPTModel(vocab_size=50257, context_length=8, emb_dim=16, n_layers=2,
                           num_heads=2, qkv_bias=False)
        problemas = " ".join(problemas_de_compatibilidade(pequeno, "124M"))
        for trecho in ("emb_dim", "n_layers", "num_heads", "qkv_bias"):
            self.assertIn(trecho, problemas)


class TestSafetensors(unittest.TestCase):
    def test_ida_e_volta(self):
        pesos = {"a": torch.randn(3, 4), "b.c": torch.arange(5.0), "vazio": torch.zeros(0)}
        with tempfile.TemporaryDirectory() as pasta:
            caminho = pathlib.Path(pasta) / "x.safetensors"
            escrever_safetensors(pesos, caminho)
            lidos = ler_safetensors(caminho)
        self.assertEqual(set(lidos), set(pesos))
        for nome, t in pesos.items():
            self.assertTrue(torch.equal(lidos[nome], t), nome)


class TestMapeamento(unittest.TestCase):
    def setUp(self):
        self.p = pesos_falsos_gpt2()

    def test_forward_igual_ao_gpt2_de_referencia(self):
        modelo = carregar_pesos_no_modelo(
            modelo_compativel(), mapear_pesos_gpt2(self.p, CAMADAS, POSICOES)
        ).eval()
        ids = torch.randint(0, VOCAB, (2, 12), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            esperado = forward_referencia_gpt2(self.p, ids)
            obtido = modelo(ids)
        self.assertTrue(torch.allclose(obtido, esperado, atol=1e-4))

    def test_transposicao_split_e_weight_tying(self):
        modelo = carregar_pesos_no_modelo(
            modelo_compativel(), mapear_pesos_gpt2(self.p, CAMADAS, POSICOES)
        )
        q, k, v = self.p["h.1.attn.c_attn.weight"].split(EMB, dim=-1)
        att = modelo.blocos[1].atencao
        self.assertTrue(torch.equal(att.W_query.weight, q.T))
        self.assertTrue(torch.equal(att.W_key.weight, k.T))
        self.assertTrue(torch.equal(att.W_value.weight, v.T))
        self.assertTrue(torch.equal(modelo.out_head.weight, self.p["wte.weight"]))
        self.assertTrue(torch.equal(modelo.out_head.weight, modelo.embeddings.tok_emb.weight))
        # cópia, não o mesmo tensor: treinar um não altera o outro
        self.assertNotEqual(modelo.out_head.weight.data_ptr(),
                            modelo.embeddings.tok_emb.weight.data_ptr())

    def test_prefixo_transformer_e_recorte_do_contexto(self):
        com_prefixo = {"transformer." + k: t for k, t in self.p.items()}
        modelo = carregar_pesos_no_modelo(
            modelo_compativel(context_length=8), mapear_pesos_gpt2(com_prefixo, CAMADAS, 8)
        )
        self.assertTrue(torch.equal(modelo.embeddings.pos_emb.weight, self.p["wpe.weight"][:8]))

    def test_erros_de_shape_e_de_cobertura(self):
        mapa = mapear_pesos_gpt2(self.p, CAMADAS, POSICOES)
        with self.assertRaises(ValueError):          # sem bias em Q/K/V
            carregar_pesos_no_modelo(modelo_compativel(qkv_bias=False), mapa)
        incompleto = dict(mapa)
        del incompleto["norm_final.scale"]
        with self.assertRaises(ValueError):
            carregar_pesos_no_modelo(modelo_compativel(), incompleto)
        errado = dict(mapa)
        errado["norm_final.scale"] = torch.ones(EMB + 1)
        with self.assertRaises(ValueError):
            carregar_pesos_no_modelo(modelo_compativel(), errado)
        with self.assertRaises(ValueError):
            mapear_pesos_gpt2(self.p, CAMADAS, POSICOES + 1)


class TestCarregarPesosGPT2(unittest.TestCase):
    def test_caminho_completo_com_arquivo_local(self):
        tamanhos = {"teste": dict(emb_dim=EMB, n_layers=CAMADAS, num_heads=CABECAS)}
        with tempfile.TemporaryDirectory() as pasta, \
                mock.patch.dict(pretrained.TAMANHOS_GPT2, tamanhos):
            caminho = pathlib.Path(pasta) / "model.safetensors"
            escrever_safetensors(pesos_falsos_gpt2(), caminho)
            modelo = carregar_pesos_gpt2(modelo_compativel(), "teste", caminho=caminho)
        self.assertIsInstance(modelo, GPTModel)
        self.assertTrue(torch.equal(modelo.norm_final.shift, pesos_falsos_gpt2()["ln_f.bias"]))

    def test_incompativel_falha_antes_de_baixar(self):
        pequeno = GPTModel(vocab_size=50257, context_length=8, emb_dim=16, n_layers=2, num_heads=2)
        with mock.patch.object(pretrained, "baixar_pesos_gpt2") as baixar:
            with self.assertRaises(ValueError):
                carregar_pesos_gpt2(pequeno, "124M")
            baixar.assert_not_called()

    def test_ponte_cai_nos_pesos_aleatorios_sem_baixar(self):
        from _modelo_pretreinado import obter_modelo_pretreinado

        config = dict(vocab_size=50257, context_length=8, emb_dim=16, n_layers=2,
                      num_heads=2, drop_rate=0.0, qkv_bias=False)
        with mock.patch.object(pretrained, "baixar_pesos_gpt2") as baixar, \
                mock.patch("builtins.print"):
            modelo = obter_modelo_pretreinado(config, seed=3)
            baixar.assert_not_called()
        referencia = GPTModel(seed=3, **config)
        self.assertTrue(torch.equal(modelo.out_head.weight, referencia.out_head.weight))


if __name__ == "__main__":
    unittest.main()

"""Executa os experimentos da Sprint 6 em sequência.

Detecta dinamicamente quais experimentos já existem (mesmo padrão do
run_all_sprint5.py), então roda mesmo que só uma parte da dupla já tenha
enviado o código: exp23-exp24 (fine-tuning e avaliação de classificação,
João) e exp25-exp26 (pesos pré-treinados e fine-tuning por instrução, Laura).

    python experiments/run_all_sprint6.py
"""

import importlib
import pathlib
import sys

PASTA = pathlib.Path(__file__).parent
PREFIXOS = ("exp23", "exp24", "exp25", "exp26")


def modulos_existentes():
    nomes = []
    for prefixo in PREFIXOS:
        achados = sorted(PASTA.glob(f"{prefixo}_*.py"))
        nomes.extend(a.stem for a in achados)
    return nomes


def main() -> int:
    import _comum  # noqa: F401  (ajusta o sys.path)

    modulos = modulos_existentes()
    ausentes = [p for p in PREFIXOS if not any(n.startswith(p) for n in modulos)]
    if ausentes:
        print(f"[nota] {', '.join(ausentes)} ainda não estão na pasta — "
              f"rodando os {len(modulos)} experimentos disponíveis.")

    falhas = []
    for nome in modulos:
        try:
            importlib.import_module(nome).main()
        except Exception as erro:  # pragma: no cover
            falhas.append((nome, erro))
            print(f"\n[ERRO] {nome}: {erro}")

    print("\n" + "=" * 78)
    if falhas:
        print(f"{len(falhas)} experimento(s) falharam: {[f[0] for f in falhas]}")
        return 1
    print(f"Todos os {len(modulos)} experimentos da Sprint 6 rodaram com sucesso.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

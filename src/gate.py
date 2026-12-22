"""Quality gate: o modelo só segue se passar nos critérios combinados com o negócio.

Uso:  python -m src.gate [pasta]     (padrão: artifacts/candidato)
Sai com código 1 se reprovar, o que faz o GitHub Actions ficar vermelho.
"""
import json
import sys
from pathlib import Path

from src.config import DIR_ARTEFATOS, P


def checar(metadata: dict) -> list[tuple[str, bool, str]]:
    g = P["gate"]
    t, b = metadata["metricas_teste"], metadata["baseline_teste"]
    return [
        ("PR-AUC mínima", t["pr_auc"] >= g["pr_auc_min"], f"{t['pr_auc']:.3f} >= {g['pr_auc_min']}"),
        ("Melhor que não fazer nada", t["lucro"] > b["lucro"], f"R$ {t['lucro']:,.0f} > R$ {b['lucro']:,.0f}"),
        ("Lucro por 1.000 clientes", t["lucro_por_1000"] > g["lucro_min_por_1000"],
         f"R$ {t['lucro_por_1000']:,.0f} > R$ {g['lucro_min_por_1000']}"),
    ]


def main(pasta: Path) -> int:
    metadata = json.loads((pasta / "metadata.json").read_text(encoding="utf-8"))
    resultado = checar(metadata)
    for nome, ok, detalhe in resultado:
        print(f"[{'OK ' if ok else 'FALHOU'}] {nome}: {detalhe}")
    aprovado = all(ok for _, ok, _ in resultado)
    print("Quality gate:", "APROVADO" if aprovado else "REPROVADO")
    return 0 if aprovado else 1


if __name__ == "__main__":
    pasta = Path(sys.argv[1]) if len(sys.argv) > 1 else DIR_ARTEFATOS / "candidato"
    sys.exit(main(pasta))

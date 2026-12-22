"""Registro de modelos simples: models/champion/ é o modelo em produção.

Cada promoção arquiva o campeão anterior em models/historico/vN/ e incrementa
a versão. Como tudo fica no Git, dá para voltar a qualquer versão (rollback).

Uso:  python -m src.registry promover [pasta]   (padrão: artifacts/candidato)
      python -m src.registry info
"""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib

from src.config import DIR_ARTEFATOS, DIR_MODELOS

CAMPEAO = DIR_MODELOS / "champion"


def carregar():
    meta = json.loads((CAMPEAO / "metadata.json").read_text(encoding="utf-8"))
    return joblib.load(CAMPEAO / "model.joblib"), meta


def existe_campeao() -> bool:
    return (CAMPEAO / "metadata.json").exists()


def promover(origem: Path) -> int:
    versao = 1
    if existe_campeao():
        _, antigo = carregar()
        versao = antigo["versao"] + 1
        destino = DIR_MODELOS / "historico" / f"v{antigo['versao']}"
        if destino.exists():
            shutil.rmtree(destino)
        shutil.move(str(CAMPEAO), str(destino))
    shutil.copytree(origem, CAMPEAO)
    meta = json.loads((CAMPEAO / "metadata.json").read_text(encoding="utf-8"))
    meta["versao"] = versao
    meta["promovido_em"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    (CAMPEAO / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Modelo promovido a campeão: v{versao} ({meta['modelo']})")
    return versao


def info() -> None:
    if not existe_campeao():
        print("Nenhum campeão registrado.")
        return
    _, m = carregar()
    t = m["metricas_teste"]
    print(f"Campeão v{m['versao']} | {m['modelo']} | commit {m['git_sha']} | limiar {t['limiar']:.2f} "
          f"| PR-AUC {t['pr_auc']:.3f} | lucro/1000 R$ {t['lucro_por_1000']:,.0f}")


if __name__ == "__main__":
    acao = sys.argv[1] if len(sys.argv) > 1 else "info"
    if acao == "promover":
        promover(Path(sys.argv[2]) if len(sys.argv) > 2 else DIR_ARTEFATOS / "candidato")
    else:
        info()

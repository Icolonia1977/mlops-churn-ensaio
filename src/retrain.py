"""Retreino champion/challenger.

O desafiante usa o mesmo algoritmo do campeão, re-treinado numa janela
recente que inclui o mês novo (já com rótulos). Os dois disputam no MESMO
pedaço do mês novo que nenhum deles viu. Só promove se o desafiante der mais lucro.

Uso:  python -m src.retrain --mes 2026-03
"""
import argparse
import json
from datetime import datetime, timezone

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from src.config import DIR_ARTEFATOS, DIR_RELATORIOS, P
from src.data import ALVO, FEATURES, carregar, todos_os_meses
from src.features import candidatos
from src.registry import carregar as carregar_campeao
from src.registry import promover
from src.train import avaliar, git_sha, perfil_referencia, salvar_artefatos


def retreinar(mes: str) -> dict:
    seed = P["seed"]
    campeao, meta = carregar_campeao()

    meses = todos_os_meses()
    janela = meses[: meses.index(mes)][-(P["dados"]["janela_retreino_meses"] - 1):]
    novo = carregar([mes])
    novo_treino, resto = train_test_split(novo, test_size=0.5, stratify=novo[ALVO], random_state=seed)
    novo_val, disputa = train_test_split(resto, test_size=0.5, stratify=resto[ALVO], random_state=seed)

    treino = pd.concat([carregar(janela), novo_treino], ignore_index=True)
    familia = meta["modelo"]
    desafiante = clone(candidatos(seed)[familia]).fit(treino[FEATURES], treino[ALVO])
    limiar = avaliar(desafiante, novo_val)["limiar"]
    base = pd.concat([treino, novo_val], ignore_index=True)
    desafiante = clone(candidatos(seed)[familia]).fit(base[FEATURES], base[ALVO])

    r_campeao = avaliar(campeao, disputa, meta["metricas_teste"]["limiar"])
    r_desafiante = avaliar(desafiante, disputa, limiar)
    promove = r_desafiante["lucro"] > r_campeao["lucro"]

    print(f"Disputa em {len(disputa)} clientes de {mes} que nenhum modelo viu:")
    print(pd.DataFrame([{"modelo": f"campeão v{meta['versao']}", **r_campeao},
                        {"modelo": "desafiante", **r_desafiante}])
          [["modelo", "pr_auc", "limiar", "contatados", "lucro"]].to_string(index=False))

    if promove:
        saida = DIR_ARTEFATOS / "desafiante"
        novo_meta = {
            **meta,
            "versao": None,
            "treinado_em": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "git_sha": git_sha(),
            "meses_treino": janela + [f"{mes} (75%)"],
            "mes_teste": f"{mes} (25% de disputa)",
            "metricas_validacao": avaliar(desafiante, novo_val, limiar),
            "metricas_teste": r_desafiante,
            "baseline_teste": avaliar(clone(candidatos(seed)["baseline"]).fit(base[FEATURES], base[ALVO]), disputa, 1.0),
            "referencia": perfil_referencia(base, desafiante),
            "retreino": {"mes": mes, "campeao_anterior": meta["versao"], "lucro_campeao_disputa": r_campeao["lucro"]},
        }
        salvar_artefatos(desafiante, novo_meta, saida)
        promover(saida)
    else:
        print("Desafiante não superou o campeão: nada muda em produção.")

    resumo = {"mes": mes, "promovido": promove, "campeao": r_campeao, "desafiante": r_desafiante}
    DIR_RELATORIOS.mkdir(parents=True, exist_ok=True)
    (DIR_RELATORIOS / f"retreino_{mes}.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mes", required=True)
    retreinar(ap.parse_args().mes)

"""Monitoramento do modelo em produção.

1. Data drift (sem rótulo, no início do mês): os dados de hoje se parecem com os
   de treino? Medido pelo PSI (Population Stability Index) de cada variável e do score.
   PSI < 0,10 estável | 0,10 a 0,25 atenção | > 0,25 mudança relevante.
2. Desempenho (com rótulo, 30 dias depois): o modelo ainda dá o lucro prometido?

Uso:  python -m src.monitor --mes 2026-03                 (só drift)
      python -m src.monitor --mes 2026-03 --com-rotulos   (drift + desempenho)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.config import DIR_RELATORIOS, P
from src.data import ALVO, COLUNAS_CAT, COLUNAS_NUM, FEATURES, carregar
from src.registry import carregar as carregar_campeao
from src.train import avaliar


def psi(ref, atual, eps: float = 1e-4) -> float:
    ref = np.clip(np.asarray(ref, dtype=float), eps, None)
    atual = np.clip(np.asarray(atual, dtype=float), eps, None)
    return float(np.sum((atual - ref) * np.log(atual / ref)))


def props_num(valores, bordas) -> np.ndarray:
    cont, _ = np.histogram(valores, bins=np.r_[-np.inf, bordas, np.inf])
    return cont / cont.sum()


def status(valor: float) -> str:
    m = P["monitor"]
    return "critico" if valor > m["psi_critico"] else "atencao" if valor > m["psi_alerta"] else "ok"


def drift(df: pd.DataFrame, modelo, ref: dict) -> pd.DataFrame:
    linhas = []
    for col in COLUNAS_NUM:
        r = ref["num"][col]
        linhas.append((col, psi(r["props"], props_num(df[col], r["bordas"]))))
    for col in COLUNAS_CAT:
        r = ref["cat"][col]
        atual = df[col].value_counts(normalize=True)
        cats = sorted(set(r) | set(atual.index))
        linhas.append((col, psi([r.get(c, 0) for c in cats], [atual.get(c, 0) for c in cats])))
    prob = modelo.predict_proba(df[FEATURES])[:, 1]
    linhas.append(("score_do_modelo", psi(ref["score"]["props"], props_num(prob, ref["score"]["bordas"]))))
    tab = pd.DataFrame(linhas, columns=["variavel", "psi"]).round(3)
    tab["status"] = tab["psi"].map(status)
    return tab.sort_values("psi", ascending=False)


def monitorar(mes: str, com_rotulos: bool = False) -> dict:
    modelo, meta = carregar_campeao()
    df = carregar([mes], com_alvo=com_rotulos)
    tab = drift(df, modelo, meta["referencia"])
    criticos = tab.loc[tab["status"] == "critico", "variavel"].tolist()

    relatorio = {
        "mes": mes,
        "versao_modelo": meta["versao"],
        "drift": tab.to_dict(orient="records"),
        "variaveis_criticas": criticos,
        "desempenho": None,
    }
    motivos = [f"drift crítico em {', '.join(criticos)}"] if criticos else []

    if com_rotulos:
        # O gatilho é a PR-AUC: o lucro de um único mês é ruidoso demais para decidir sozinho.
        atual = avaliar(modelo, df, meta["metricas_teste"]["limiar"])
        esperado = meta["metricas_teste"]["pr_auc"]
        queda = 1 - atual["pr_auc"] / esperado
        relatorio["desempenho"] = {
            **atual,
            "pr_auc_esperada": esperado,
            "queda_pr_auc": round(queda, 3),
            "lucro_por_1000_esperado": meta["metricas_teste"]["lucro_por_1000"],
        }
        if queda > P["monitor"]["queda_pr_auc_max"]:
            motivos.append(f"PR-AUC caiu {queda:.0%}")

    relatorio["precisa_retreino"] = bool(motivos)
    relatorio["motivos"] = motivos
    salvar(relatorio, tab)

    print(f"Monitoramento {mes} | modelo v{meta['versao']}")
    print(tab.to_string(index=False))
    if relatorio["desempenho"]:
        d = relatorio["desempenho"]
        print(f"PR-AUC {d['pr_auc']:.3f} (esperada {d['pr_auc_esperada']:.3f}, variação {-d['queda_pr_auc']:+.0%}); "
              f"lucro por 1.000 clientes R$ {d['lucro_por_1000']:,.0f} (no teste: R$ {d['lucro_por_1000_esperado']:,.0f}); "
              f"churn real {d['taxa_churn']:.1%}")
    print("Precisa retreino:", "SIM - " + "; ".join(motivos) if motivos else "não")

    if os.getenv("GITHUB_OUTPUT"):  # repassa a decisão para o próximo passo do workflow
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"precisa_retreino={'true' if motivos else 'false'}\n")
    return relatorio


def salvar(rel: dict, tab: pd.DataFrame) -> None:
    DIR_RELATORIOS.mkdir(parents=True, exist_ok=True)
    base = DIR_RELATORIOS / f"monitor_{rel['mes']}"
    base.with_suffix(".json").write_text(json.dumps(rel, indent=2, ensure_ascii=False), encoding="utf-8")
    linhas = [f"# Monitoramento {rel['mes']} (modelo v{rel['versao_modelo']})", "",
              "| Variável | PSI | Status |", "| --- | --- | --- |"]
    linhas += [f"| {r.variavel} | {r.psi:.3f} | {r.status} |" for r in tab.itertuples()]
    if rel["desempenho"]:
        d = rel["desempenho"]
        linhas += ["", f"PR-AUC {d['pr_auc']:.3f} (esperada {d['pr_auc_esperada']:.3f}, variação {-d['queda_pr_auc']:+.0%}); "
                       f"lucro por 1.000 clientes R$ {d['lucro_por_1000']:,.0f} (no teste: R$ {d['lucro_por_1000_esperado']:,.0f})"]
    linhas += ["", f"**Precisa retreino:** {'sim - ' + '; '.join(rel['motivos']) if rel['precisa_retreino'] else 'não'}"]
    base.with_suffix(".md").write_text("\n".join(linhas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mes", required=True)
    ap.add_argument("--com-rotulos", action="store_true")
    a = ap.parse_args()
    monitorar(a.mes, a.com_rotulos)

"""Treino: compara candidatos, escolhe pelo LUCRO na validação, confirma no teste.

Divisão TEMPORAL (nunca aleatória em churn): treina no passado, valida no mês
seguinte, testa no mês mais recente. É assim que o modelo será usado.

Uso:  python -m src.train          -> artefatos em artifacts/candidato/
"""
import json
import os
import subprocess
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from src.business import lucro, melhor_limiar
from src.config import DIR_ARTEFATOS, DIR_RELATORIOS, P
from src.data import ALVO, COLUNAS_CAT, COLUNAS_NUM, FEATURES, carregar
from src.features import candidatos


def avaliar(modelo, df: pd.DataFrame, limiar: float | None = None) -> dict:
    """Métricas técnicas + de negócio. Sem limiar, escolhe o que maximiza o lucro."""
    y = df[ALVO].to_numpy()
    prob = modelo.predict_proba(df[FEATURES])[:, 1]
    if limiar is None:
        limiar, valor = melhor_limiar(y, prob)
    else:
        valor = lucro(y, prob >= limiar)
    contatar = prob >= limiar
    return {
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
        "pr_auc": round(float(average_precision_score(y, prob)), 4),
        "limiar": float(limiar),
        "contatados": int(contatar.sum()),
        "precisao": round(float(precision_score(y, contatar, zero_division=0)), 4),
        "recall": round(float(recall_score(y, contatar, zero_division=0)), 4),
        "lucro": float(valor),
        "lucro_por_1000": round(float(valor) / len(df) * 1000, 2),
        "n": int(len(df)),
        "taxa_churn": round(float(y.mean()), 4),
    }


def comparar_candidatos(treino: pd.DataFrame, val: pd.DataFrame, seed: int):
    linhas, modelos = [], {}
    for nome, pipe in candidatos(seed).items():
        modelos[nome] = pipe.fit(treino[FEATURES], treino[ALVO])
        linhas.append({"modelo": nome, **avaliar(pipe, val)})
    return pd.DataFrame(linhas), modelos


def perfil_referencia(df: pd.DataFrame, modelo) -> dict:
    """Foto da distribuição dos dados de treino: é contra ela que o monitoramento compara."""
    ref = {"num": {}, "cat": {}}
    for col in COLUNAS_NUM:
        bordas = np.unique(np.quantile(df[col], np.linspace(0, 1, 11)))
        cont, _ = np.histogram(df[col], bins=np.r_[-np.inf, bordas[1:-1], np.inf])
        ref["num"][col] = {"bordas": bordas[1:-1].tolist(), "props": (cont / cont.sum()).tolist()}
    for col in COLUNAS_CAT:
        ref["cat"][col] = df[col].value_counts(normalize=True).round(6).to_dict()
    prob = modelo.predict_proba(df[FEATURES])[:, 1]
    bordas = np.unique(np.quantile(prob, np.linspace(0, 1, 11)))
    cont, _ = np.histogram(prob, bins=np.r_[-np.inf, bordas[1:-1], np.inf])
    ref["score"] = {"bordas": bordas[1:-1].tolist(), "props": (cont / cont.sum()).tolist()}
    return ref


def git_sha() -> str:
    if os.getenv("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:7]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "sem-git"


def salvar_artefatos(modelo, metadata: dict, saida) -> None:
    saida.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, saida / "model.joblib")
    (saida / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (saida / "model_card.md").write_text(model_card(metadata), encoding="utf-8")


def model_card(m: dict) -> str:
    t = m["metricas_teste"]
    b = m["baseline_teste"]
    return f"""# Model card: churn ConectaNet

| Campo | Valor |
| --- | --- |
| Algoritmo | {m['modelo']} |
| Treinado em | {m['treinado_em']} (commit {m['git_sha']}) |
| Dados de treino | {', '.join(m['meses_treino'])} |
| Limiar de contato | {t['limiar']:.2f} |

## Desempenho no teste ({m['mes_teste']})

| Métrica | Modelo | Não fazer nada |
| --- | --- | --- |
| ROC-AUC | {t['roc_auc']:.3f} | {b['roc_auc']:.3f} |
| PR-AUC | {t['pr_auc']:.3f} | {b['pr_auc']:.3f} |
| Clientes contatados | {t['contatados']} de {t['n']} | {b['contatados']} |
| Precisão / recall | {t['precisao']:.1%} / {t['recall']:.1%} | - |
| Lucro da campanha | R$ {t['lucro']:,.0f} | R$ {b['lucro']:,.0f} |

## Uso pretendido e limites

- Priorizar clientes para a campanha mensal de retenção. Não usar para negar serviço ou crédito.
- Decisão final com humano: o time de retenção pode não contatar um cliente indicado.
- Dados pessoais: só `id_cliente` sai do modelo; nada de nome, CPF ou contato no pipeline.
- Retreinar se o monitoramento indicar drift crítico ou queda de lucro acima do limite.
"""


def registrar_experimento(resultados: pd.DataFrame, escolhido: str, sha: str) -> None:
    DIR_RELATORIOS.mkdir(parents=True, exist_ok=True)
    caminho = DIR_RELATORIOS / "experimentos.csv"
    r = resultados.copy()
    r.insert(0, "data_hora", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"))
    r.insert(1, "git_sha", sha)
    r["escolhido"] = r["modelo"] == escolhido
    r.to_csv(caminho, mode="a", header=not caminho.exists(), index=False)


def treinar(saida=DIR_ARTEFATOS / "candidato") -> dict:
    d, seed = P["dados"], P["seed"]
    treino = carregar(d["meses_treino"])
    val = carregar([d["mes_validacao"]])
    teste = carregar([d["mes_teste"]])

    resultados, modelos = comparar_candidatos(treino, val, seed)
    print("\nComparação na validação (" + d["mes_validacao"] + "):")
    print(resultados[["modelo", "roc_auc", "pr_auc", "limiar", "contatados", "lucro"]].to_string(index=False))

    reais = resultados[resultados["modelo"] != "baseline"]
    melhor = reais.sort_values(["lucro", "pr_auc"], ascending=False).iloc[0]
    nome, limiar = melhor["modelo"], float(melhor["limiar"])

    # Modelo final: mesmo algoritmo, re-treinado com treino + validação.
    base = pd.concat([treino, val], ignore_index=True)
    final = clone(candidatos(seed)[nome]).fit(base[FEATURES], base[ALVO])
    baseline = clone(candidatos(seed)["baseline"]).fit(base[FEATURES], base[ALVO])

    sha = git_sha()
    metadata = {
        "modelo": nome,
        "versao": None,  # definida na promoção (src.registry)
        "treinado_em": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "git_sha": sha,
        "meses_treino": d["meses_treino"] + [d["mes_validacao"]],
        "mes_teste": d["mes_teste"],
        "metricas_validacao": melhor.drop("modelo").to_dict(),
        "metricas_teste": avaliar(final, teste, limiar),
        "baseline_teste": avaliar(baseline, teste, 1.0),
        "referencia": perfil_referencia(base, final),
        "params": P,
    }
    salvar_artefatos(final, metadata, saida)
    registrar_experimento(resultados, nome, sha)
    t = metadata["metricas_teste"]
    print(f"\nEscolhido: {nome} | limiar {limiar:.2f} | teste {d['mes_teste']}: "
          f"PR-AUC {t['pr_auc']:.3f}, lucro R$ {t['lucro']:,.0f} contatando {t['contatados']}")
    print(f"Artefatos em {saida}")
    return metadata


if __name__ == "__main__":
    treinar()

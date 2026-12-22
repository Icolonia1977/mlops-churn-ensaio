"""Dados de clientes da ConectaNet (provedor de internet fictício).

Na vida real esta etapa lê do data warehouse. Aqui os dados são SIMULADOS para
que a aula controle o que acontece em produção: em 2026-03 um concorrente
lança um plano mais barato e a rede tem instabilidade (drift).

Uso:  python -m src.data            -> gera todos os meses em data/raw/
"""
import numpy as np
import pandas as pd

from src.config import DIR_DADOS, P

ID = "id_cliente"
ALVO = "churn_30d"
COLUNAS_NUM = [
    "tempo_cliente_meses",
    "mensalidade",
    "chamados_suporte_90d",
    "quedas_conexao_mes",
    "uso_gb_mes",
    "atraso_pagamento_dias",
]
COLUNAS_CAT = ["plano", "tem_fidelidade", "canal_aquisicao", "regiao"]
FEATURES = COLUNAS_NUM + COLUNAS_CAT

DOMINIOS = {
    "plano": {"basico", "padrao", "premium"},
    "tem_fidelidade": {"sim", "nao"},
    "canal_aquisicao": {"loja", "online", "televendas"},
    "regiao": {"Sudeste", "Sul", "Nordeste", "Centro-Oeste", "Norte"},
}


def gerar_mes(mes: str, n: int, seed: int, cenario: str = "normal") -> pd.DataFrame:
    """Gera a foto de n clientes ativos no início do mês, com o rótulo de churn nos 30 dias seguintes."""
    rng = np.random.default_rng(seed + int(mes.replace("-", "")))
    concorrente = cenario == "concorrente"

    plano = rng.choice(["basico", "padrao", "premium"], n, p=[0.50, 0.35, 0.15])
    preco_base = pd.Series(plano).map({"basico": 89, "padrao": 129, "premium": 199}).to_numpy()
    reajuste = 1.15 if concorrente else 1.0
    mensalidade = np.round(preco_base * reajuste + rng.normal(0, 8, n), 2)
    tempo = np.clip(rng.exponential(20, n).astype(int) + 1, 1, 72)
    fidelidade = rng.choice(["sim", "nao"], n, p=[0.4, 0.6])
    chamados = rng.poisson(1.4 if concorrente else 0.8, n)
    quedas = rng.poisson(2.0 if concorrente else 1.0, n)
    uso = np.round(rng.lognormal(4.5, 0.6, n), 1)
    atraso = np.where(rng.random(n) < 0.15, rng.integers(5, 61, n), 0)
    canal = rng.choice(["loja", "online", "televendas"], n, p=[0.3, 0.5, 0.2])
    regiao = rng.choice(
        ["Sudeste", "Sul", "Nordeste", "Centro-Oeste", "Norte"], n, p=[0.45, 0.2, 0.2, 0.1, 0.05]
    )

    # Relação "verdadeira" (desconhecida pelo modelo). Com o concorrente,
    # o cliente fica mais sensível a preço: isso é concept drift.
    sensibilidade_preco = 0.025 if concorrente else 0.012
    logit = (
        -2.3
        - 0.04 * tempo
        + 0.35 * chamados
        + 0.30 * quedas
        + sensibilidade_preco * (mensalidade - 120)
        - 0.9 * (fidelidade == "sim")
        + 0.03 * atraso
        + 0.3 * (canal == "televendas")
        - 0.002 * (uso - 90)
    )
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    return pd.DataFrame(
        {
            ID: [f"{mes.replace('-', '')}-{i:05d}" for i in range(n)],
            "mes_referencia": mes,
            "tempo_cliente_meses": tempo,
            "mensalidade": mensalidade,
            "chamados_suporte_90d": chamados,
            "quedas_conexao_mes": quedas,
            "uso_gb_mes": uso,
            "atraso_pagamento_dias": atraso,
            "plano": plano,
            "tem_fidelidade": fidelidade,
            "canal_aquisicao": canal,
            "regiao": regiao,
            ALVO: churn,
        }
    )


def todos_os_meses() -> list[str]:
    d = P["dados"]
    return d["meses_treino"] + [d["mes_validacao"], d["mes_teste"]] + d["meses_producao"]


def gerar_todos() -> None:
    DIR_DADOS.mkdir(parents=True, exist_ok=True)
    d = P["dados"]
    for mes in todos_os_meses():
        cenario = d["cenarios"].get(mes, "normal")
        df = gerar_mes(mes, d["clientes_por_mes"], P["seed"], cenario)
        df.to_csv(DIR_DADOS / f"clientes_{mes}.csv", index=False)
        print(f"{mes}: {len(df)} clientes, churn {df[ALVO].mean():.1%} ({cenario})")


def carregar(meses: list[str], com_alvo: bool = True) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(DIR_DADOS / f"clientes_{m}.csv") for m in meses], ignore_index=True)
    if not com_alvo:
        df = df.drop(columns=[ALVO], errors="ignore")
    validar(df, com_alvo=com_alvo)
    return df


def validar(df: pd.DataFrame, com_alvo: bool = True) -> None:
    """Contrato de dados: se a base vier quebrada, o pipeline para AQUI, não no modelo."""
    problemas = []
    esperadas = [ID] + FEATURES + ([ALVO] if com_alvo else [])
    faltando = [c for c in esperadas if c not in df.columns]
    if faltando:
        raise ValueError(f"Colunas ausentes: {faltando}")
    nulos = df[esperadas].isna().sum()
    if nulos.any():
        problemas.append(f"nulos: {nulos[nulos > 0].to_dict()}")
    if df[ID].duplicated().any():
        problemas.append("id_cliente duplicado")
    if (df["tempo_cliente_meses"] < 1).any():
        problemas.append("tempo_cliente_meses < 1")
    if (df["mensalidade"] <= 0).any():
        problemas.append("mensalidade <= 0")
    for col, dominio in DOMINIOS.items():
        fora = set(df[col].unique()) - dominio
        if fora:
            problemas.append(f"{col} com valores fora do domínio: {fora}")
    if com_alvo and not set(df[ALVO].unique()) <= {0, 1}:
        problemas.append("alvo fora de {0, 1}")
    if problemas:
        raise ValueError("Validação dos dados falhou: " + "; ".join(problemas))


if __name__ == "__main__":
    gerar_todos()

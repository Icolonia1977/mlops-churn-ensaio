"""Produção: scoring em lote da base do mês com o modelo campeão.

Gera a lista de clientes para a campanha de retenção. Em produção roda todo
início de mês (GitHub Actions agendado); a saída iria para o CRM.

Uso:  python -m src.predict --mes 2026-02
"""
import argparse

import pandas as pd

from src.business import ganho_por_retido
from src.config import DIR_SAIDAS, P
from src.data import FEATURES, ID, carregar
from src.registry import carregar as carregar_campeao


def pontuar(mes: str) -> pd.DataFrame:
    modelo, meta = carregar_campeao()
    base = carregar([mes], com_alvo=False)  # em produção o rótulo ainda não existe
    limiar = meta["metricas_teste"]["limiar"]
    saida = pd.DataFrame(
        {
            ID: base[ID],
            "prob_churn": modelo.predict_proba(base[FEATURES])[:, 1].round(4),
        }
    )
    saida["contatar"] = saida["prob_churn"] >= limiar
    saida["versao_modelo"] = meta["versao"]
    saida["mes_referencia"] = mes

    DIR_SAIDAS.mkdir(parents=True, exist_ok=True)
    arquivo = DIR_SAIDAS / f"score_{mes}.csv"
    saida.sort_values("prob_churn", ascending=False).to_csv(arquivo, index=False)

    lista = saida[saida["contatar"]]
    esperado = lista["prob_churn"].sum() * ganho_por_retido() - len(lista) * P["negocio"]["custo_acao"]
    print(f"{mes}: {len(saida)} clientes pontuados com o modelo v{meta['versao']}; "
          f"{len(lista)} para contatar; lucro esperado R$ {esperado:,.0f}")
    print(f"Arquivo: {arquivo}")
    return saida


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mes", required=True)
    pontuar(ap.parse_args().mes)

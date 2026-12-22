"""Métrica de negócio: quanto dinheiro a campanha de retenção gera.

Cada cliente contatado custa `custo_acao`. Um cliente que ia cancelar e foi
contatado fica com probabilidade `taxa_sucesso_retencao`, e isso vale
`valor_cliente_retido`. Logo, só compensa contatar quem tem chance de churn
acima de custo / (taxa x valor) = 60 / (0,30 x 600) = 33%.
"""
import numpy as np
import pandas as pd

from src.config import P

NEG = P["negocio"]


def ganho_por_retido(neg: dict = NEG) -> float:
    return neg["taxa_sucesso_retencao"] * neg["valor_cliente_retido"]


def ponto_equilibrio(neg: dict = NEG) -> float:
    """Probabilidade mínima de churn para o contato se pagar."""
    return neg["custo_acao"] / ganho_por_retido(neg)


def lucro(y, contatar, neg: dict = NEG) -> float:
    y = np.asarray(y)
    contatar = np.asarray(contatar).astype(bool)
    acertos = int((contatar & (y == 1)).sum())
    return acertos * ganho_por_retido(neg) - int(contatar.sum()) * neg["custo_acao"]


def curva_lucro(y, prob, neg: dict = NEG) -> pd.DataFrame:
    limiares = np.round(np.arange(0.01, 1.0, 0.01), 2)
    prob = np.asarray(prob)
    return pd.DataFrame(
        {
            "limiar": limiares,
            "contatados": [int((prob >= t).sum()) for t in limiares],
            "lucro": [lucro(y, prob >= t, neg) for t in limiares],
        }
    )


def melhor_limiar(y, prob, neg: dict = NEG) -> tuple[float, float]:
    curva = curva_lucro(y, prob, neg)
    melhor = curva.loc[curva["lucro"].idxmax()]
    # Se nenhuma campanha dá lucro, a melhor decisão é não contatar ninguém.
    if melhor["lucro"] <= 0:
        return 1.0, 0.0
    return float(melhor["limiar"]), float(melhor["lucro"])

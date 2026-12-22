"""Testes que rodam a cada push. Rápidos (segundos) e sem depender de arquivos."""
import numpy as np
import pandas as pd
import pytest

from src.business import lucro, melhor_limiar, ponto_equilibrio
from src.data import ALVO, FEATURES, gerar_mes, validar
from src.features import candidatos
from src.monitor import psi


@pytest.fixture(scope="module")
def amostra():
    return gerar_mes("2025-07", 1500, seed=1)


# --- Contrato de dados -------------------------------------------------------
def test_dados_validos_passam(amostra):
    validar(amostra)


def test_coluna_faltando_quebra(amostra):
    with pytest.raises(ValueError, match="Colunas ausentes"):
        validar(amostra.drop(columns=["mensalidade"]))


def test_categoria_desconhecida_quebra(amostra):
    ruim = amostra.copy()
    ruim.loc[0, "plano"] = "ultra"
    with pytest.raises(ValueError, match="fora do domínio"):
        validar(ruim)


def test_taxa_de_churn_plausivel(amostra):
    assert 0.03 < amostra[ALVO].mean() < 0.25


# --- Regra de negócio --------------------------------------------------------
def test_ponto_de_equilibrio():
    assert ponto_equilibrio() == pytest.approx(60 / (0.30 * 600))


def test_lucro_conta_acertos_e_custos():
    y = np.array([1, 1, 0, 0])
    contatar = np.array([1, 0, 1, 0])
    # 1 acerto vale 0,30 x 600 = 180; 2 contatos custam 120
    assert lucro(y, contatar) == pytest.approx(180 - 120)


def test_sem_lucro_possivel_nao_contata_ninguem():
    limiar, valor = melhor_limiar(np.zeros(10), np.full(10, 0.9))
    assert (limiar, valor) == (1.0, 0.0)


# --- Modelo ------------------------------------------------------------------
def test_modelos_treinam_e_devolvem_probabilidades(amostra):
    for nome, pipe in candidatos(seed=1).items():
        prob = pipe.fit(amostra[FEATURES], amostra[ALVO]).predict_proba(amostra[FEATURES])[:, 1]
        assert prob.min() >= 0 and prob.max() <= 1, nome


def test_modelo_aceita_categoria_nova(amostra):
    pipe = candidatos(seed=1)["regressao_logistica"].fit(amostra[FEATURES], amostra[ALVO])
    nova = amostra.head(1).copy()
    nova["regiao"] = "Exterior"  # não pode derrubar a produção
    assert pipe.predict_proba(nova[FEATURES]).shape == (1, 2)


# --- Monitoramento -----------------------------------------------------------
def test_psi_zero_para_distribuicoes_iguais():
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0)


def test_psi_alto_para_distribuicoes_diferentes():
    assert psi([0.9, 0.1], [0.1, 0.9]) > 0.25

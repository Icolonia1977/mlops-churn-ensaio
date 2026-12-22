"""Pré-processamento + modelos candidatos, sempre dentro de um Pipeline.

Pipeline = o pré-processamento viaja junto com o modelo. Em produção não há
como esquecer de padronizar uma coluna ou codificar uma categoria.
"""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import COLUNAS_CAT, COLUNAS_NUM


def preprocessador() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), COLUNAS_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), COLUNAS_CAT),
        ]
    )


def candidatos(seed: int) -> dict[str, Pipeline]:
    modelos = {
        "baseline": DummyClassifier(strategy="prior"),
        "regressao_logistica": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=seed
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15, random_state=seed
        ),
    }
    return {nome: Pipeline([("prep", preprocessador()), ("modelo", m)]) for nome, m in modelos.items()}

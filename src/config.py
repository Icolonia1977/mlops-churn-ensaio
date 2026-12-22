"""Configuração central: tudo o que muda entre experimentos fica em params.json."""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
P = json.loads((RAIZ / "params.json").read_text(encoding="utf-8"))

DIR_DADOS = RAIZ / "data" / "raw"
DIR_ARTEFATOS = RAIZ / "artifacts"
DIR_MODELOS = RAIZ / "models"
DIR_RELATORIOS = RAIZ / "reports"
DIR_SAIDAS = RAIZ / "outputs"

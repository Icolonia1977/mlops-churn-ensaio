# mlops-churn

Caso completo de MLOps para ensino: prever quais clientes da ConectaNet (provedor de internet fictício) vão cancelar e decidir quem contatar na campanha de retenção. Os dados são simulados; em 2026-03 um concorrente muda o mercado e o modelo precisa ser retreinado.

## Rodar no Google Colab

Abra `notebooks/01_mlops_churn_colab.ipynb` no Colab (File > Open notebook > GitHub) e siga as células.

## Rodar no terminal

```bash
pip install -r requirements.txt
pytest -q                                   # testes
python -m src.data                          # gera os dados (data/raw/)
python -m src.train                         # compara modelos, gera artifacts/candidato/
python -m src.gate                          # quality gate
python -m src.registry promover             # candidato vira campeão v1 (models/champion/)
python -m src.predict --mes 2026-02         # scoring em lote -> outputs/
python -m src.monitor --mes 2026-03         # drift (PSI)
python -m src.monitor --mes 2026-03 --com-rotulos
python -m src.retrain --mes 2026-03         # champion/challenger
```

## Estrutura

| Caminho | Papel |
| --- | --- |
| `params.json` | Toda a configuração: meses, regra de negócio, limites do gate e do monitor |
| `src/data.py` | Geração simulada e contrato de dados (`validar`) |
| `src/business.py` | Lucro da campanha e melhor limiar |
| `src/features.py` | Pipeline de pré-processamento e modelos candidatos |
| `src/train.py` | Treino, escolha pelo lucro, model card, log de experimentos |
| `src/gate.py` | Quality gate (sai com erro se reprovar) |
| `src/registry.py` | Campeão em `models/champion/`, histórico em `models/historico/` |
| `src/predict.py` | Scoring em lote |
| `src/monitor.py` | PSI por variável e desempenho com rótulos |
| `src/retrain.py` | Retreino champion/challenger |
| `.github/workflows/ci.yml` | A cada push: testes, treino e gate |
| `.github/workflows/producao.yml` | Mensal: scoring, monitoramento, retreino e Pull Request |

## GitHub Actions: configuração única

Settings > Actions > General > Workflow permissions: marque **Read and write permissions** e **Allow GitHub Actions to create and approve pull requests**.

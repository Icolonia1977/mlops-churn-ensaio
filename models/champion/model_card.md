# Model card: churn ConectaNet

| Campo | Valor |
| --- | --- |
| Algoritmo | regressao_logistica |
| Treinado em | 2026-12-22 02:04 UTC (commit bf14259) |
| Dados de treino | 2025-10, 2025-11, 2025-12, 2026-01, 2026-02, 2026-03 (75%) |
| Limiar de contato | 0.30 |

## Desempenho no teste (2026-03 (25% de disputa))

| Métrica | Modelo | Não fazer nada |
| --- | --- | --- |
| ROC-AUC | 0.804 | 0.500 |
| PR-AUC | 0.553 | 0.208 |
| Clientes contatados | 217 de 1000 | 0 |
| Precisão / recall | 48.4% / 50.5% | - |
| Lucro da campanha | R$ 5,880 | R$ 0 |

## Uso pretendido e limites

- Priorizar clientes para a campanha mensal de retenção. Não usar para negar serviço ou crédito.
- Decisão final com humano: o time de retenção pode não contatar um cliente indicado.
- Dados pessoais: só `id_cliente` sai do modelo; nada de nome, CPF ou contato no pipeline.
- Retreinar se o monitoramento indicar drift crítico ou queda de lucro acima do limite.

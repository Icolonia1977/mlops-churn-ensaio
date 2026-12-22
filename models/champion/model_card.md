# Model card: churn ConectaNet

| Campo | Valor |
| --- | --- |
| Algoritmo | regressao_logistica |
| Treinado em | 2026-12-22 02:04 UTC (commit cfb83e4) |
| Dados de treino | 2025-07, 2025-08, 2025-09, 2025-10, 2025-11, 2025-12 |
| Limiar de contato | 0.31 |

## Desempenho no teste (2026-01)

| Métrica | Modelo | Não fazer nada |
| --- | --- | --- |
| ROC-AUC | 0.771 | 0.500 |
| PR-AUC | 0.306 | 0.098 |
| Clientes contatados | 193 de 4000 | 0 |
| Precisão / recall | 45.1% / 22.3% | - |
| Lucro da campanha | R$ 4,080 | R$ 0 |

## Uso pretendido e limites

- Priorizar clientes para a campanha mensal de retenção. Não usar para negar serviço ou crédito.
- Decisão final com humano: o time de retenção pode não contatar um cliente indicado.
- Dados pessoais: só `id_cliente` sai do modelo; nada de nome, CPF ou contato no pipeline.
- Retreinar se o monitoramento indicar drift crítico ou queda de lucro acima do limite.

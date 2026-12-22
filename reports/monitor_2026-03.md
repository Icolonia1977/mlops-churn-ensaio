# Monitoramento 2026-03 (modelo v1)

| Variável | PSI | Status |
| --- | --- | --- |
| mensalidade | 1.563 | critico |
| quedas_conexao_mes | 0.532 | critico |
| score_do_modelo | 0.347 | critico |
| chamados_suporte_90d | 0.314 | critico |
| tempo_cliente_meses | 0.002 | ok |
| uso_gb_mes | 0.002 | ok |
| plano | 0.001 | ok |
| regiao | 0.001 | ok |
| atraso_pagamento_dias | 0.000 | ok |
| canal_aquisicao | 0.000 | ok |
| tem_fidelidade | 0.000 | ok |

PR-AUC 0.553 (esperada 0.306, variação +80%); lucro por 1.000 clientes R$ 7,020 (no teste: R$ 1,020)

**Precisa retreino:** sim - drift crítico em mensalidade, quedas_conexao_mes, score_do_modelo, chamados_suporte_90d

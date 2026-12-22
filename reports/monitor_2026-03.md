# Monitoramento 2026-03 (modelo v2)

| Variável | PSI | Status |
| --- | --- | --- |
| mensalidade | 1.211 | critico |
| quedas_conexao_mes | 0.459 | critico |
| score_do_modelo | 0.378 | critico |
| chamados_suporte_90d | 0.239 | atencao |
| tempo_cliente_meses | 0.001 | ok |
| plano | 0.001 | ok |
| uso_gb_mes | 0.001 | ok |
| atraso_pagamento_dias | 0.000 | ok |
| tem_fidelidade | 0.000 | ok |
| canal_aquisicao | 0.000 | ok |
| regiao | 0.000 | ok |

PR-AUC 0.596 (esperada 0.553, variação +8%); lucro por 1.000 clientes R$ 8,025 (no teste: R$ 5,880)

**Precisa retreino:** sim - drift crítico em mensalidade, quedas_conexao_mes, score_do_modelo

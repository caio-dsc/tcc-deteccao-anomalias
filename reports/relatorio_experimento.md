# Relatório do experimento completo — UCI 235

## Fonte dos dados

Individual Household Electric Power Consumption — UCI Machine Learning Repository.
DOI: https://doi.org/10.24432/C58K54
Licença: CC BY 4.0. O arquivo bruto não é versionado no Git.

## Auditoria do processamento

- Medições brutas: 2,075,259
- Dias no CSV diário: 1,442
- Dias completos: 1,358
- Dias parciais/ambíguos: 84
- Dias sem nenhuma medição válida: 9
- Medições válidas para consumo diário: 2,049,280
- Timestamps distintos processados: 2,049,280
- Registros com timestamp repetido: 0
- Primeiro dia: 2006-12-16
- Último dia: 2010-11-26
- Tamanho do arquivo bruto: 132,960,755 bytes

## Protocolo experimental

- 30 rodadas, sementes de 42 a 71.
- 40 anomalias sintéticas por rodada, intensidade moderada e 50% de picos.
- Divisão cronológica: 40% iniciais dos dias completos para calibração (mínimo de 30 dias), restante para teste.
- Anomalias inseridas somente no período de teste.
- IQR calibrado apenas no período de calibração.
- Z-score e média móvel usam valores de referência limpos anteriores à data avaliada.
- Todos os detectores avaliados nas mesmas observações de teste.

## Resultados agregados

| method | configuration | runs | calibration_records | evaluation_records | injected_anomalies_per_run | precision_mean | precision_std | recall_mean | recall_std | f1_mean | f1_std | fpr_mean | fpr_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Média móvel | window=7, rel_threshold=0.3 | 30 | 544 | 814 | 40 | 0.12805119471978946 | 0.016948851845121588 | 0.5358333333333333 | 0.08032351969437067 | 0.20668900983433766 | 0.028029037314450524 | 0.18811369509043932 | 0.0029500945546797955 |
| Z-score móvel | window=7, threshold=3.0 | 30 | 544 | 814 | 40 | 0.15749316035211916 | 0.03874886566243079 | 0.16666666666666663 | 0.04971181316162278 | 0.1618171623956238 | 0.04377258901578868 | 0.04547803617571059 | 0.001494431121534834 |
| Média móvel | window=30, rel_threshold=0.3 | 30 | 544 | 814 | 40 | 0.08436100667999559 | 0.011960383136549234 | 0.5316666666666667 | 0.08092496879648854 | 0.14561233810014013 | 0.02084528279576072 | 0.29771748492678723 | 0.003617624096385267 |
| Z-score móvel | window=30, threshold=3.0 | 30 | 544 | 814 | 40 | 0.1621417212332544 | 0.05711157960440371 | 0.08583333333333334 | 0.03576945656546246 | 0.11208701527999453 | 0.04393449313592433 | 0.022437553832902673 | 0.0011497648406514518 |
| IQR | k=1.5 | 30 | 544 | 814 | 40 | 0.5 | 0.5085476277156078 | 0.016666666666666666 | 0.021104556352848896 | 0.03198912387794975 | 0.039768976310177964 | 0.0 | 0.0 |

As métricas representam avaliação com anomalias sintéticas; não são validação de eventos reais rotulados.

Arquivos detalhados: resumo_metricas.csv e resultados_por_execucao.csv.

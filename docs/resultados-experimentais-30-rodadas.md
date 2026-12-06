# Resultados experimentais — 30 rodadas

## Resumo

A avaliação foi executada com a base oficial **Individual Household Electric Power Consumption**, da UCI Machine Learning Repository, após regenerar o CSV diário com a validação de calendário. Foram realizadas 30 rodadas com sementes de 42 a 71, 40 anomalias sintéticas por rodada e os mesmos 814 dias de teste para todos os detectores.

O maior F1-score médio foi obtido pelo detector de média móvel com janela de 7 dias: **20,67% ± 2,80 p.p.** Esse resultado veio acompanhado de revocação média de 53,58% e taxa de falsos positivos de 18,81%. Portanto, ele identificou mais anomalias artificiais, mas também produziu mais falsos alertas do que o Z-score.

## Auditoria e qualidade dos dados

| Indicador | Resultado |
|---|---:|
| Medições brutas na UCI | 2.075.259 |
| Medições válidas utilizadas no consumo diário | 2.049.280 |
| Registros que não entraram no cálculo do consumo | 25.979 |
| Período | 16/12/2006 a 26/11/2010 |
| Dias do calendário preservados | 1.442 |
| Dias completos | 1.358 |
| Dias parciais ou ambíguos | 84 |
| Dias sem nenhuma medição válida | 9 |
| Timestamps repetidos | 0 |
| Minutos sem medição válida, frente a 1.440 por dia | 27.200 |
| Cobertura média diária | 98,69% |

As nove datas sem qualquer medição válida foram: **29/04/2007, 14/06/2009, 13/01/2010, 18/08/2010, 19/08/2010, 20/08/2010, 21/08/2010, 26/09/2010 e 27/09/2010**.

Essas datas foram preservadas como parciais, com zero medições válidas, cobertura zero e consumo ausente (NaN). A ausência de dados não foi interpretada como consumo igual a zero. O total de 84 dias parciais inclui essas nove datas.

## Protocolo experimental

- Foram utilizadas somente as 1.358 datas classificadas como completas.
- A divisão foi cronológica: 544 dias iniciais para calibração e 814 dias para teste.
- Foram inseridas 40 anomalias sintéticas em cada rodada, com intensidade moderada: fator 1,3 para picos e 0,7 para quedas, em proporção de 50% para cada tipo.
- As anomalias foram inseridas somente no período de teste.
- O IQR foi calibrado exclusivamente com os 544 dias de calibração.
- Z-score e média móvel utilizaram valores de referência limpos anteriores à data avaliada, evitando contaminar o histórico com as anomalias inseridas.
- Todos os detectores foram avaliados nas mesmas 814 observações em cada rodada.
- As métricas foram calculadas em 30 rodadas com sementes de 42 a 71. A tabela apresenta a média e o desvio-padrão entre as rodadas.

## Comparação dos detectores

Valores em porcentagem, apresentados como **média ± desvio-padrão** entre 30 rodadas.

| Método | Configuração | Precisão | Revocação | F1-score | FPR |
|---|---|---:|---:|---:|---:|
| Média móvel | Janela 7; limiar 0,30 | 12,81 ± 1,69 | 53,58 ± 8,03 | **20,67 ± 2,80** | 18,81 ± 0,30 |
| Z-score móvel | Janela 7; limiar 3,0 | 15,75 ± 3,87 | 16,67 ± 4,97 | 16,18 ± 4,38 | 4,55 ± 0,15 |
| Média móvel | Janela 30; limiar 0,30 | 8,44 ± 1,20 | 53,17 ± 8,09 | 14,56 ± 2,08 | 29,77 ± 0,36 |
| Z-score móvel | Janela 30; limiar 3,0 | 16,21 ± 5,71 | 8,58 ± 3,58 | 11,21 ± 4,39 | 2,24 ± 0,11 |
| IQR | k = 1,5 | 50,00 ± 50,85 | 1,67 ± 2,11 | 3,20 ± 3,98 | 0,00 ± 0,00 |

FPR corresponde à taxa de falsos positivos.

## Interpretação

A média móvel com janela de 7 dias apresentou o maior F1-score médio e a maior revocação entre as configurações avaliadas. Sua FPR média de 18,81% indica, porém, um custo relevante em falsos alertas. A janela de 30 dias manteve revocação semelhante, mas elevou a FPR para 29,77% e reduziu o F1-score médio.

O Z-score com janela de 7 dias apresentou F1-score médio de 16,18% e FPR de 4,55%, um compromisso mais conservador: em comparação à média móvel, identificou uma parcela menor das anomalias inseridas, mas gerou menos falsos positivos. A janela de 30 dias reduziu ainda mais a FPR, porém sua revocação média caiu para 8,58%.

O IQR com k = 1,5 apresentou FPR médio de 0% e revocação média de 1,67%. A precisão média de 50% deve ser lida com cautela porque o método emitiu poucos alertas; a alta variabilidade da precisão (desvio-padrão de 50,85 p.p.) evidencia essa instabilidade. Neste protocolo de anomalias moderadas, o IQR foi muito conservador.

Não há um método universalmente superior em todos os critérios. A escolha depende do equilíbrio desejado entre identificar anomalias e limitar falsos alertas.

## Limitações e uso no TCC

A avaliação utiliza anomalias artificiais, não rótulos reais de eventos anormais. Os resultados medem o comportamento dos detectores sob o protocolo descrito; não comprovam a capacidade de identificar falhas, desperdício ou eventos reais de consumo. A base representa uma única residência, e as anomalias sintéticas moderadas não cobrem todas as formas possíveis de comportamento atípico.

Para o texto acadêmico, descreva a média e o desvio-padrão das 30 execuções, informe os parâmetros e ressalte que a validação é feita com rótulos sintéticos. Não apresente esses valores como desempenho em anomalias reais.

## Arquivos de reprodução

- CSV diário regenerado: data/processed/consumo_diario.csv
- Resumo de métricas: reports/resumo_metricas.csv
- Resultados por execução: reports/resultados_por_execucao.csv
- Relatório de auditoria e protocolo: reports/relatorio_experimento.md

O arquivo bruto não é armazenado no Git. Ele pode ser obtido com `python scripts/download_uci_dataset.py` e processado com `python process_data.py`. Para reproduzir as 30 rodadas, execute `python run_experiments.py`.

## Referência do conjunto de dados

HEBRAIL, Georges; BERARD, Alice. *Individual Household Electric Power Consumption*. UCI Machine Learning Repository, 2006. DOI: [10.24432/C58K54](https://doi.org/10.24432/C58K54). Licença: CC BY 4.0.

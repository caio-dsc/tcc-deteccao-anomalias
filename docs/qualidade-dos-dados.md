# Qualidade e pré-processamento dos dados

## Validação dos registros

O pipeline valida as colunas obrigatórias, converte data/hora e potência ativa,
remove registros sem timestamp válido e potências ausentes, não finitas ou
negativas. Potência igual a zero permanece válida.

Os timestamps são normalizados para a resolução de minuto. Registros que
compartilham o mesmo minuto são preservados e contabilizados; não são removidos
automaticamente. Como o dataset não informa explicitamente o fuso/offset em cada
linha, uma repetição pode ser duplicata de ingestão ou uma hora repetida durante
uma transição de horário de verão.

## Indicadores diários

O CSV diário apresenta:

- `valid_measurements`: número de registros válidos recebidos;
- `unique_timestamps`: quantidade de minutos distintos;
- `duplicate_measurements`: quantidade de registros adicionais para um minuto
  já observado;
- `missing_minutes`: diferença entre 1.440 e a quantidade de minutos distintos,
  limitada a zero;
- `coverage`: minutos distintos divididos por 1.440, limitada a 100%;
- `data_quality`: classificação do dia.

Um dia é `complete` somente quando apresenta 1.440 minutos distintos e nenhum
timestamp repetido. Os demais dias são classificados como `partial`. A soma de
energia dos registros válidos é mantida, mas dias parciais/ambíguos não entram
nos detectores.

O calendário diário é preservado entre a primeira e a última data observada,
inclusive quando uma data não possui nenhuma medição válida. Nesses dias,
`valid_measurements` e `unique_timestamps` são zero, `coverage` é zero,
`missing_minutes` é 1.440 e `consumption_kwh` permanece ausente (`NaN`).
A ausência de dados não é convertida em consumo igual a zero.

## Consumo diário

A potência ativa média em kW é dividida por 60 para obter a energia de cada
intervalo de um minuto em kWh. Os intervalos válidos são somados por data.

Não há imputação de valores ausentes. O processamento não tenta inferir qual
registro repetido seria correto nem assume que todos os dias tenham exatamente
24 horas locais durante transições de horário de verão.

## Limitações

- O dataset não registra offset/fuso horário por medição.
- Dias incompletos não são interpolados.
- A regra operacional de completude considera 1.440 timestamps distintos e sem
  repetição; dias de 23 ou 25 horas exigem tratamento específico com informação
  temporal validada.
- Os resultados estatísticos dependem da quantidade e da qualidade dos dias
  completos disponíveis.

## Como executar e verificar

```bash
python process_data.py
python -m pytest tests/ -q
```

O comando de processamento informa registros brutos, válidos, descartados,
timestamps repetidos e a quantidade de dias completos e parciais.

# Etapa 2 — Qualidade e pré-processamento dos dados

## Alterações

O pipeline agora valida as colunas obrigatórias, converte data/hora e potência,
remove linhas sem timestamp válido e potências ausentes, não finitas ou negativas.
Potência igual a zero continua sendo considerada uma medição válida.

Os timestamps são normalizados para a resolução de minuto. Os registros que
compartilham o mesmo minuto **não são removidos automaticamente**. O dataset foi
coletado em horário local e não informa explicitamente o fuso/offset em cada linha;
portanto, timestamps repetidos podem ser duplicatas de importação ou representar
uma hora repetida em uma transição de horário de verão. Sem informação adicional,
a remoção automática poderia descartar consumo real.

## Novos campos no CSV diário

- `unique_timestamps`: quantidade de minutos distintos no dia.
- `duplicate_measurements`: quantidade de registros além do primeiro para um
  mesmo minuto.
- `missing_minutes`: diferença entre 1.440 e a quantidade de minutos distintos,
  limitada ao mínimo zero.

O campo `valid_measurements` continua contando os registros válidos recebidos.
A cobertura (`coverage`) passa a ser calculada com base nos minutos distintos,
limitada a 100%.

Um dia é `complete` somente quando contém 1.440 minutos distintos e nenhum
registro com timestamp repetido. Os demais são `partial`. Os detectores existentes
filtram `data_quality == "complete"`, então dias incompletos ou ambíguos não entram
na detecção.

## Limitações que permanecem

- O dataset não fornece offset de fuso horário em cada registro. Por isso, uma
  transição de horário de verão não pode ser distinguida com certeza de uma
  duplicação de ingestão apenas pelo timestamp local.
- Não há imputação de minutos ausentes.
- O consumo dos dias parciais/ambíguos continua sendo somado e exibido, mas esses
  dias são identificados como `partial` e não devem ser usados pelos detectores.
- A regra usa 1.440 minutos como referência de dia padrão. Se o estudo passar a
  tratar explicitamente dias de 23/25 horas, será necessário incorporar a zona
  `Europe/Paris` e um protocolo de localização temporal validado para o período.

## Como verificar

```bash
python process_data.py
python -m pytest tests/ -q
```

O comando de processamento apresenta um resumo de registros brutos, válidos,
descartados, timestamps repetidos e dias completos/parciais. O CSV gerado contém
as novas colunas de diagnóstico.

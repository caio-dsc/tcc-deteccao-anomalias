# Aplicação da Etapa 2 no repositório

Esta entrega contém arquivos para copiar sobre a raiz do repositório GitHub.

## Arquivos

1. Substitua `src/preprocessing.py` pelo arquivo desta entrega.
2. Substitua `process_data.py` pelo arquivo desta entrega.
3. Adicione `tests/test_preprocessing_quality.py`.
4. Adicione `docs/qualidade-dos-dados.md`.

## Executar

No terminal, na pasta raiz do projeto e com o ambiente virtual ativado:

```bash
python process_data.py
python -m pytest tests/ -q
```

Revise o resumo impresso e abra `data/processed/consumo_diario.csv` para verificar
as colunas novas: `unique_timestamps`, `duplicate_measurements` e `missing_minutes`.

## Compatibilidade e atenção

Os detectores atuais utilizam `data_quality == "complete"` e continuam compatíveis
com a classificação `complete`/`partial`. As novas colunas são adicionais; os
campos existentes permanecem disponíveis. O CSV processado será regenerado com
os novos diagnósticos.

A avaliação do dataset completo e a comparação das contagens finais devem ser
feitas no ambiente do projeto, onde o arquivo bruto da UCI está disponível. O
arquivo bruto não foi incluído nesta entrega. Não publique o resultado sem antes
executar os testes antigos e novos, comparar as contagens e atualizar a descrição
metodológica do TCC para refletir as regras novas.

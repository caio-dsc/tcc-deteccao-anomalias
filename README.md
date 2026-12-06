# Detecção de Anomalias no Consumo Diário de Energia Elétrica

Protótipo acadêmico em Python para processar séries temporais de consumo residencial de energia elétrica, sinalizar observações atípicas e comparar métodos estatísticos interpretáveis.

**Status:** protótipo funcional. O processamento, os três detectores estatísticos, o dashboard e a avaliação experimental estão implementados. A validação com anomalias reais rotuladas permanece como trabalho futuro.

- **Demonstração:** [abrir o dashboard no Streamlit](https://tcc-deteccao-anomalias-cdsc.streamlit.app/)
- **Dataset:** [Individual Household Electric Power Consumption — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

> Os alertas são candidatos a anomalia. Não confirmam, isoladamente, desperdício de energia, falha elétrica ou erro de medição.

## Visão geral

O sistema transforma medições de potência ativa, registradas nominalmente a cada minuto, em consumo diário (kWh). Em seguida, aplica detectores estatísticos e apresenta os resultados em uma aplicação Streamlit.

O dashboard possui duas páginas:

1. **Análise histórica:** série temporal, seleção de período, configuração do detector, alertas e exportação dos alertas em CSV.
2. **Avaliação experimental:** injeção controlada de anomalias sintéticas, comparação dos detectores nas mesmas observações e cálculo de métricas.

## Métodos implementados

| Método | Descrição | Parâmetros |
|---|---|---|
| Z-score em janela móvel | Compara o consumo observado com a média e o desvio-padrão das observações completas anteriores. | Janela e limiar absoluto. |
| Intervalo interquartil (IQR) | Sinaliza valores abaixo ou acima das cercas de Tukey. | Fator (k). |
| Desvio relativo à média móvel | Compara o consumo observado com a média das observações completas anteriores. | Janela e limiar relativo. |

As janelas móveis contam observações classificadas como completas; dias parciais não ocupam posições na janela. Os detectores aceitam uma série de referência separada da série avaliada, permitindo avaliar dados alterados sem contaminar o histórico estatístico.

O projeto também contém um detector complementar Isolation Forest. Ele não integra a comparação estatística principal descrita neste momento.

## Dados e qualidade do pré-processamento

O dataset da UCI contém medições de uma residência e deve ser baixado separadamente. O arquivo bruto não é versionado no GitHub.

O pré-processamento:

- valida as colunas de data, horário e potência ativa;
- remove registros com data/hora inválida, potência ausente, não finita ou negativa;
- mantém potência igual a zero como medição válida;
- normaliza timestamps para a resolução de minuto;
- calcula o consumo diário em kWh;
- identifica timestamps repetidos sem removê-los automaticamente;
- classifica como completos somente os dias com 1.440 timestamps distintos e sem repetição.

Timestamps repetidos são preservados porque o dataset não fornece o fuso horário/offset de cada registro. Assim, não é possível distinguir com certeza uma duplicata de ingestão de uma hora repetida por transição de horário de verão. Dias com timestamp repetido são marcados como parciais/ambíguos e não participam dos detectores.

### Colunas do CSV processado

O arquivo `data/processed/consumo_diario.csv` contém:

| Coluna | Descrição |
|---|---|
| `date` | Data do registro diário. |
| `consumption_kwh` | Consumo diário calculado em kWh. |
| `valid_measurements` | Quantidade de medições válidas recebidas no dia. |
| `coverage` | Proporção de minutos distintos em relação a 1.440, limitada a 100%. |
| `data_quality` | `complete` ou `partial`. |
| `unique_timestamps` | Quantidade de minutos distintos no dia. |
| `duplicate_measurements` | Quantidade de registros além do primeiro para um mesmo minuto. |
| `missing_minutes` | Diferença entre 1.440 e os minutos distintos, limitada a zero. |

Mais detalhes estão em [docs/qualidade-dos-dados.md](docs/qualidade-dos-dados.md).

## Tecnologias

- Python
- pandas e NumPy
- Streamlit
- Plotly
- scikit-learn
- pytest
- GitHub Actions para execução automatizada dos testes

As dependências principais estão em [requirements.txt](requirements.txt). O arquivo [requirements-freeze.txt](requirements-freeze.txt) registra as versões do ambiente utilizado no desenvolvimento.

## Estrutura do repositório

```text
tcc-deteccao-anomalias/
├── .github/
│   └── workflows/
│       └── tests.yml
├── data/
│   ├── raw/                       # Dataset bruto (não versionado)
│   └── processed/                 # CSV diário processado
├── docs/
│   └── qualidade-dos-dados.md
├── pages/
│   └── 1_Avaliacao.py             # Avaliação experimental
├── src/
│   ├── preprocessing.py           # Preparação e agregação
│   ├── detectors.py               # Detectores estatísticos
│   ├── injection.py               # Injeção de anomalias
│   ├── metrics.py                 # Métricas
│   └── isolation_forest.py        # Detector complementar
├── tests/                         # Testes automatizados
├── app.py                         # Dashboard histórico
├── process_data.py                # Pipeline de pré-processamento
├── run_experiments.py             # Experimentos repetidos em lote
├── requirements.txt
├── requirements-freeze.txt
└── pytest.ini
```

## Requisitos

- Git;
- Python 3.12 ou 3.14;
- pip;
- conexão com a internet para instalar as dependências e baixar o dataset.

## Instalação

### 1. Clonar o repositório

```bash
git clone https://github.com/caio-dsc/tcc-deteccao-anomalias.git
cd tcc-deteccao-anomalias
```

### 2. Criar e ativar o ambiente virtual

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux ou macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar as dependências

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Para reproduzir exatamente o conjunto de versões registrado durante o desenvolvimento, use o arquivo congelado em vez de `requirements.txt`:

```bash
pip install -r requirements-freeze.txt
```

## Obtenção e processamento dos dados

1. Baixe e valide automaticamente o arquivo oficial:

```bash
python scripts/download_uci_dataset.py
```

O script obtém o ZIP diretamente da UCI, verifica o cabeçalho e a quantidade de 2.075.259 medições e extrai somente household_power_consumption.txt para data/raw/. O diretório bruto é ignorado pelo Git e não será enviado ao repositório.

Também é possível baixar o arquivo manualmente na [página oficial da UCI](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).

2. Na raiz do repositório, execute:

```bash
python process_data.py
```

O CSV diário será gravado em `data/processed/consumo_diario.csv`. O terminal apresenta um resumo de registros brutos, válidos, descartados, timestamps repetidos e dias completos/parciais.

## Executar o dashboard

Depois de gerar o CSV processado:

```bash
streamlit run app.py
```

O Streamlit exibirá o endereço local para abrir o dashboard no navegador.

Na página histórica, a detecção é calculada sobre a série completa antes da aplicação do filtro de datas. Isso preserva o histórico anterior necessário no início do período exibido. Dias parciais são mostrados separadamente e não são sinalizados pelos métodos estatísticos.

## Avaliação experimental

A avaliação em lote utiliza um protocolo cronológico:

1. seleciona somente dias completos;
2. reserva os primeiros 40% dos dias completos para calibração, respeitando o mínimo de 30 observações;
3. utiliza os dias restantes como conjunto de teste;
4. injeta anomalias somente no conjunto de teste;
5. calcula referências móveis sobre a série original, sem as alterações sintéticas e usando apenas observações anteriores;
6. calcula os quartis do IQR exclusivamente no período de calibração;
7. compara todos os métodos sobre as mesmas observações do teste.

Por padrão, o script executa 30 rodadas com sementes consecutivas a partir de 42, inserindo 40 anomalias por rodada, com 50% de picos e intensidade moderada.

Execute:

```bash
python run_experiments.py
```

Parâmetros podem ser configurados pela linha de comando:

```bash
python run_experiments.py --runs 30 --seed 42 --anomalies 40
python run_experiments.py --runs 50 --seed 100 --anomalies 40 --intensity strong
python run_experiments.py --runs 30 --calibration-fraction 0.5
```

Os resultados são gravados em:

- `results/resultados_por_execucao.csv`: métricas de cada método em cada rodada;
- `results/resultados.csv`: média e desvio-padrão das métricas por configuração.

A auditoria da base UCI e os resultados finais das 30 rodadas estão documentados em [docs/resultados-experimentais-30-rodadas.md](docs/resultados-experimentais-30-rodadas.md).

A página **Avaliação dos Detectores** executa uma rodada com parâmetros interativos e apresenta as matrizes de confusão, métricas e anomalias inseridas.

## Métricas

| Métrica | Interpretação |
|---|---|
| Precisão | Proporção dos alertas que correspondem a anomalias inseridas. |
| Revocação | Proporção das anomalias inseridas que foram identificadas. |
| F1-score | Média harmônica entre precisão e revocação. |
| FPR | Proporção dos registros normais classificados incorretamente como anomalia. |

Os experimentos repetidos apresentam média e desvio-padrão para cada métrica. As contagens da matriz de confusão também são registradas por execução.

## Testes automatizados

Execute localmente:

```bash
python -m pytest tests/ -q
```

A integração contínua do GitHub Actions executa a suíte em Python 3.12 e 3.14 a cada push nas branches configuradas e em Pull Requests direcionados à branch principal.

## Limitações conhecidas

- O dataset representa uma única residência, em um período histórico específico.
- Não há rótulos reais de anomalias na base original.
- As anomalias inseridas são artificiais e não representam necessariamente todos os eventos reais.
- A validação experimental ainda depende do protocolo sintético; é necessária validação futura com dados reais rotulados.
- A regra de completude considera 1.440 minutos por dia. O tratamento explícito de dias de 23 ou 25 horas exigiria informação temporal/fuso validada.
- O IQR usa a distribuição do período de calibração; o dashboard histórico utiliza a distribuição dos dias completos disponíveis para análise retrospectiva.

## Trabalhos futuros

- Validar os detectores com dados reais rotulados.
- Avaliar outras residências e períodos.
- Investigar sazonalidade, dias úteis, finais de semana e variáveis climáticas.
- Comparar os métodos estatísticos com Isolation Forest sob o mesmo protocolo.
- Estudar calibração adaptativa e limiares por contexto.
- Ampliar testes de integração, cobertura e monitoramento da aplicação.

## Referência do dataset

HEBRAIL, Georges; BERARD, Alice. *Individual Household Electric Power Consumption*. UCI Machine Learning Repository, 2006. DOI: [10.24432/C58K54](https://doi.org/10.24432/C58K54).

---

Projeto desenvolvido para fins acadêmicos. Alertas e métricas devem ser interpretados de acordo com a qualidade dos dados e o protocolo experimental descrito.

# Detecção de Anomalias no Consumo Diário de Energia Elétrica

Protótipo acadêmico desenvolvido em Python para analisar séries temporais de consumo residencial de energia elétrica e sinalizar observações que se afastam do comportamento histórico.

**Status:** protótipo funcional. Os três detectores estatísticos estão implementados; a validação experimental e a robustez da comparação entre métodos continuam em evolução.

- **Demonstração on-line:** [abrir aplicação no Streamlit](https://tcc-deteccao-anomalias-cdsc.streamlit.app/)
- **Dataset:** [Individual Household Electric Power Consumption — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

> Os alertas representam candidatos a anomalia. Eles não confirmam, por si só, desperdício de energia, falha elétrica ou erro de medição.

## 1. Visão geral

O projeto processa medições de potência ativa registradas em intervalos de um minuto, agrega os valores em consumo diário (kWh) e aplica métodos estatísticos interpretáveis para identificar possíveis comportamentos atípicos.

A aplicação Streamlit está organizada em duas áreas principais:

1. **Análise histórica:** visualização do consumo diário, seleção do período, escolha do detector e apresentação dos dias sinalizados.
2. **Avaliação experimental:** injeção controlada de anomalias sintéticas, comparação das previsões com os rótulos gerados e cálculo de métricas.

### Métodos implementados

| Método | Funcionamento | Parâmetros principais |
|---|---|---|
| Z-score em janela móvel | Compara o consumo atual com a média e o desvio-padrão das observações anteriores. | Tamanho da janela e limiar absoluto do Z-score. |
| Intervalo interquartil (IQR) | Sinaliza valores fora das cercas de Tukey, calculadas a partir dos quartis. | Fator `k` (padrão usual: 1,5). |
| Desvio relativo à média móvel | Compara o consumo atual com a média das observações anteriores por meio de um desvio relativo. | Tamanho da janela e limiar relativo. |

Os métodos móveis utilizam observações anteriores e exigem histórico suficiente para produzir uma referência. Dias classificados como parciais não participam da detecção.

### Avaliação com anomalias sintéticas

Como o dataset não fornece rótulos confiáveis de anomalias reais, o projeto disponibiliza um procedimento de injeção artificial. Na implementação atual:

- a seleção ocorre entre dias completos elegíveis;
- a semente aleatória permite reproduzir a seleção;
- a intensidade `moderate` multiplica os consumos selecionados por `1,3` (aumento) ou `0,7` (redução);
- a intensidade `strong` utiliza os fatores `2,0` (aumento) e `0,25` (redução).

A avaliação calcula precisão, revocação, F1-score e taxa de falsos positivos (FPR), além das contagens da matriz de confusão.

## 2. Tecnologias

- Python
- pandas e NumPy
- Streamlit
- Plotly
- scikit-learn (utilizado pelo detector complementar Isolation Forest)
- pytest

As dependências gerais estão em [`requirements.txt`](requirements.txt). O arquivo [`requirements-freeze.txt`](requirements-freeze.txt) registra versões para reprodução do ambiente utilizado no desenvolvimento. Para reproduzir os experimentos, prefira instalar a versão congelada das dependências.

## 3. Estrutura do repositório

```text
tcc-deteccao-anomalias/
 ├── data/
 │   ├── raw/                    # Dataset bruto (não versionado)
 │   └── processed/              # Dataset diário processado
 ├── pages/
 │   └── 1_Avaliacao.py          # Página de avaliação experimental
 ├── src/
 │   ├── preprocessing.py        # Preparação e agregação dos dados
 │   ├── detectors.py            # Métodos estatísticos de detecção
 │   ├── injection.py            # Injeção de anomalias sintéticas
 │   ├── metrics.py              # Métricas de avaliação
 │   └── isolation_forest.py     # Detector complementar
 ├── tests/                      # Testes automatizados
 ├── app.py                      # Aplicação Streamlit
 ├── process_data.py             # Execução do pré-processamento
 ├── run_experiments.py           # Experimento em lote
 ├── run_zscore.py                # Execução auxiliar do Z-score
 ├── run_isolation_forest.py      # Execução auxiliar do Isolation Forest
 ├── compare_detectors.py         # Comparação auxiliar de resultados
 ├── requirements.txt             # Dependências gerais
 ├── requirements-freeze.txt      # Versões congeladas
 └── pytest.ini                   # Configuração dos testes
```

Os diretórios e arquivos gerados durante a execução podem variar conforme os scripts utilizados. Dados brutos e resultados experimentais não são versionados pelo Git, conforme as regras do `.gitignore`.

## 4. Requisitos

- Git;
- Python. O ambiente documentado no trabalho acadêmico utiliza Python 3.14.2;
- pip;
- conexão com a internet para obter o dataset e instalar as dependências.

A compatibilidade com outras versões do Python não é garantida por esta documentação. Para reproduzir o ambiente registrado, utilize as versões indicadas em `requirements-freeze.txt`.

## 5. Instalação

### 5.1 Clonar o repositório

```bash
git clone https://github.com/caio-dsc/tcc-deteccao-anomalias.git
cd tcc-deteccao-anomalias
```

### 5.2 Criar e ativar um ambiente virtual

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

### 5.3 Instalar as dependências

Para uma instalação com as dependências gerais:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Para reproduzir as versões congeladas do ambiente registrado no projeto, utilize `requirements-freeze.txt` em vez de `requirements.txt`:

```bash
pip install -r requirements-freeze.txt
```

## 6. Obtenção e preparação dos dados

O projeto utiliza o conjunto **Individual Household Electric Power Consumption**, disponibilizado pelo UCI Machine Learning Repository. O arquivo bruto não é armazenado no GitHub por causa de seu tamanho.

1. Acesse a [página do dataset na UCI](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).
2. Baixe o conjunto de dados e extraia o arquivo `household_power_consumption.txt`.
3. Crie o diretório `data/raw/`, caso ainda não exista.
4. Coloque o arquivo bruto neste caminho:

```text
data/raw/household_power_consumption.txt
```

5. Na raiz do repositório, execute:

```bash
python process_data.py
```

O processamento gera:

```text
data/processed/consumo_diario.csv
```

O CSV diário contém as seguintes colunas:

| Coluna | Descrição |
|---|---|
| `date` | Data de referência. |
| `consumption_kwh` | Consumo diário calculado em kWh. |
| `valid_measurements` | Quantidade de medições válidas utilizadas no dia. |
| `coverage` | Proporção de medições válidas em relação às 1.440 esperadas. |
| `data_quality` | Classificação do dia como `complete` ou `partial`. |

O processamento converte a potência ativa de kW em energia por intervalo de um minuto (kWh) e agrega os valores por data. Na implementação atual, dias com menos de 1.440 medições válidas são classificados como parciais.

## 7. Executar a aplicação

Depois de gerar `data/processed/consumo_diario.csv`, inicie o dashboard a partir da raiz do projeto:

```bash
streamlit run app.py
```

O Streamlit exibirá no terminal o endereço local para abrir a aplicação no navegador. A página principal apresenta a série histórica e permite selecionar período, método e parâmetros de detecção. A página **Avaliação** permite configurar e executar o experimento com anomalias sintéticas.

Se a aplicação informar que o arquivo `data/processed/consumo_diario.csv` não foi encontrado, execute primeiro o pré-processamento descrito na seção anterior.

## 8. Executar os experimentos em lote

Com o CSV processado disponível, execute:

```bash
python run_experiments.py
```

O script atual injeta 40 anomalias sintéticas, utiliza semente `42` e intensidade `moderate`, executa as configurações definidas no próprio script e salva a tabela de resultados em:

```text
results/resultados.csv
```

O experimento pode ser reproduzido mantendo a mesma base, o mesmo código e os mesmos parâmetros. Para alterar quantidade, intensidade, semente ou parâmetros dos detectores, edite as configurações de `run_experiments.py` ou utilize os controles disponíveis na página de avaliação do dashboard.

## 9. Executar os testes

Na raiz do repositório, com o ambiente virtual ativado, execute:

```bash
pytest -q
```

O comando executa a suíte automatizada disponível em `tests/` e apresenta o resumo dos testes aprovados ou com falha.

## 10. Métricas utilizadas

| Métrica | Interpretação |
|---|---|
| Precisão | Proporção dos alertas emitidos que correspondem a anomalias injetadas. |
| Revocação | Proporção das anomalias injetadas que foram identificadas. |
| F1-score | Média harmônica entre precisão e revocação. |
| FPR | Proporção de observações normais sinalizadas incorretamente. |

As métricas devem ser interpretadas em conjunto com o tamanho do conjunto avaliado e a quantidade de anomalias elegíveis. Um resultado de uma única execução não representa, por si só, a variabilidade do método.

## 11. Limitações conhecidas

O projeto é um protótipo acadêmico e possui limitações que precisam ser consideradas na interpretação dos resultados:

- o dataset representa uma única residência e um período histórico específico;
- não há rótulos reais que confirmem anomalias no consumo;
- a avaliação quantitativa utiliza anomalias sintéticas, que não reproduzem necessariamente eventos reais;
- na implementação atual, os métodos podem ser avaliados sobre quantidades diferentes de observações, pois as janelas móveis exigem histórico disponível;
- os valores sintéticos podem influenciar referências estatísticas posteriores e os quartis usados pelo IQR;
- os resultados de uma única semente não permitem estimar a variabilidade entre execuções.

Essas limitações orientam as próximas melhorias: validação da qualidade temporal dos dados, padronização do conjunto de avaliação, repetição dos experimentos com sementes diferentes e validação futura com dados reais rotulados.

## 12. Próximas melhorias

O desenvolvimento segue uma sequência incremental:

1. aprimorar a documentação e a reprodutibilidade;
2. validar a integridade dos registros temporais e o tratamento de duplicatas;
3. aperfeiçoar os detectores e seus parâmetros;
4. padronizar a avaliação experimental e medir a variabilidade;
5. evoluir a interface e a exportação dos resultados;
6. ampliar os testes automatizados e integrar execução contínua;
7. publicar uma versão estável após validação.

## 13. Referência do conjunto de dados

HEBRAIL, Georges; BERARD, Alice. **Individual Household Electric Power Consumption**. UCI Machine Learning Repository, 2006. DOI: [10.24432/C58K54](https://doi.org/10.24432/C58K54).

---

Projeto desenvolvido para fins acadêmicos. Os resultados apresentados pelo sistema dependem da qualidade dos dados, dos parâmetros escolhidos e do protocolo experimental utilizado.

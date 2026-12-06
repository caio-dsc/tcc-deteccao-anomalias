"""Dashboard de análise histórica do consumo residencial de energia."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.detectors import (
    detect_iqr,
    detect_moving_average,
    detect_zscore_rolling,
)

DATA_PATH = Path("data/processed/consumo_diario.csv")

st.set_page_config(
    page_title="Detecção de Anomalias",
    page_icon="⚡",
    layout="wide",
)


@st.cache_data
def load_data(path: str, modified_time: float) -> pd.DataFrame:
    """Carrega a série diária; modified_time invalida o cache após reprocessar."""
    data = pd.read_csv(path)
    required = {"date", "consumption_kwh", "data_quality"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(
            f"CSV processado sem as colunas obrigatórias: {', '.join(missing)}"
        )
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["consumption_kwh"] = pd.to_numeric(
        data["consumption_kwh"], errors="coerce"
    )
    if data["date"].isna().any():
        raise ValueError("O CSV contém datas inválidas.")
    return data.sort_values("date").reset_index(drop=True)


st.title("Detecção de Anomalias no Consumo de Energia")
st.caption(
    "Protótipo acadêmico — Z-score em janela móvel, intervalo interquartil "
    "(IQR) e desvio relativo à média móvel."
)

if not DATA_PATH.is_file():
    st.error(
        f"Arquivo não encontrado: {DATA_PATH}. Execute python process_data.py "
        "antes de iniciar o dashboard."
    )
    st.stop()

try:
    df = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except (OSError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Não foi possível carregar a série processada: {exc}")
    st.stop()

if df.empty:
    st.warning("O arquivo processado não contém registros.")
    st.stop()

# ------------------------- SIDEBAR -------------------------
with st.sidebar:
    st.header("Parâmetros")

    min_date = df["date"].min().date()
    max_date = df["date"].max().date()
    periodo = st.date_input(
        "Período",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    metodo = st.selectbox(
        "Método",
        ["Z-score em janela móvel", "IQR", "Média móvel"],
    )

    window = None
    limiar = None
    k = None
    rel = None

    if metodo == "Z-score em janela móvel":
        window = st.slider("Janela (dias completos anteriores)", 3, 60, 30)
        limiar = st.slider("Limiar (|z|)", 1.0, 5.0, 3.0, 0.1)
    elif metodo == "IQR":
        k = st.slider("Fator k (IQR)", 0.5, 3.0, 1.5, 0.1)
    else:
        window = st.slider("Janela (dias completos anteriores)", 3, 60, 30)
        rel = st.slider("Limiar de desvio relativo", 0.10, 1.00, 0.30, 0.05)

    analisar = st.button("Analisar", type="primary")

# ------------------------- PERÍODO -------------------------
if isinstance(periodo, (tuple, list)) and len(periodo) == 2:
    d0 = pd.Timestamp(periodo[0])
    d1 = pd.Timestamp(periodo[1])
    if d0 > d1:
        st.warning("Período inválido: a data inicial é posterior à final.")
        st.stop()
    period_mask = df["date"].between(d0, d1, inclusive="both")
else:
    period_mask = pd.Series(True, index=df.index)

view_base = df.loc[period_mask].copy()
if view_base.empty:
    st.warning("Nenhum registro encontrado no período selecionado.")
    st.stop()

st.subheader("Dados do período")
c1, c2, c3 = st.columns(3)
c1.metric("Registros", len(view_base))
c2.metric(
    "Dias completos",
    int(view_base["data_quality"].eq("complete").sum()),
)
c3.metric(
    "Dias parciais/ambíguos",
    int(view_base["data_quality"].ne("complete").sum()),
)

# ------------------------- DETECÇÃO -------------------------
st.info(
    "O detector é calculado sobre a série histórica completa antes do filtro "
    "de datas. Assim, o início do período visualizado mantém o histórico "
    "anterior necessário às janelas móveis."
)

if not analisar:
    st.info("Selecione os parâmetros na barra lateral e clique em Analisar.")
    st.stop()

try:
    if metodo == "Z-score em janela móvel":
        full_result = detect_zscore_rolling(
            df, window=window, threshold=limiar
        )
        anom_col = "anomaly_zscore"
        score_col = "zscore"
    elif metodo == "IQR":
        full_result = detect_iqr(df, k=k)
        anom_col = "anomaly_iqr"
        score_col = None
    else:
        full_result = detect_moving_average(
            df, window=window, rel_threshold=rel
        )
        anom_col = "anomaly_ma"
        score_col = "ma_rel_dev"
except (TypeError, ValueError) as exc:
    st.error(f"Não foi possível executar o detector: {exc}")
    st.stop()

res = full_result.loc[period_mask].copy()
res[anom_col] = res[anom_col].fillna(False).astype(bool)
anom = res.loc[res[anom_col]].copy()

total_complete = int(res["data_quality"].eq("complete").sum())
n_anom = int(res[anom_col].sum())
rate = (n_anom / total_complete * 100) if total_complete else 0.0

st.subheader("Resultados")
m1, m2, m3 = st.columns(3)
m1.metric("Dias completos avaliados", total_complete)
m2.metric("Candidatos a anomalia", n_anom)
m3.metric("Taxa entre dias completos", f"{rate:.2f}%")

st.caption(
    "Os alertas são candidatos a anomalia. A base não possui rótulos reais "
    "que confirmem desperdício, falha elétrica ou erro de medição."
)

# ------------------------- GRÁFICO -------------------------
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=res["date"],
        y=res["consumption_kwh"],
        mode="lines",
        name="Consumo diário (kWh)",
        connectgaps=False,
    )
)

partial = res.loc[res["data_quality"].ne("complete")]
if not partial.empty:
    fig.add_trace(
        go.Scatter(
            x=partial["date"],
            y=partial["consumption_kwh"],
            mode="markers",
            name="Dia parcial/ambíguo",
            marker=dict(color="gray", size=6, symbol="circle-open"),
        )
    )

if not anom.empty:
    fig.add_trace(
        go.Scatter(
            x=anom["date"],
            y=anom["consumption_kwh"],
            mode="markers",
            name="Candidato a anomalia",
            marker=dict(color="red", size=9, symbol="x"),
        )
    )

fig.update_layout(
    height=440,
    margin=dict(l=10, r=10, t=30, b=10),
    xaxis_title="Data",
    yaxis_title="Consumo (kWh)",
    legend_title="Série",
)
st.plotly_chart(fig, use_container_width=True)

# ------------------------- ALERTAS -------------------------
st.subheader("Alertas")
if anom.empty:
    st.info("Nenhuma anomalia candidata foi identificada com os parâmetros atuais.")
else:
    alert_columns = ["date", "consumption_kwh"]
    if score_col is not None:
        alert_columns.append(score_col)
    alert = anom[alert_columns].copy()

    if metodo == "Z-score em janela móvel":
        alert["tipo"] = anom["zscore"].ge(0).map(
            {True: "Pico", False: "Queda"}
        )
    elif metodo == "IQR":
        alert["tipo"] = anom["consumption_kwh"].gt(
            anom["iqr_upper"]
        ).map({True: "Pico", False: "Queda"})
    else:
        alert["tipo"] = anom["consumption_kwh"].gt(
            anom["ma_mean"]
        ).map({True: "Pico", False: "Queda"})

    alert = alert.sort_values("date")
    st.dataframe(alert, use_container_width=True)
    st.download_button(
        "Baixar alertas em CSV",
        data=alert.to_csv(index=False).encode("utf-8"),
        file_name="alertas_consumo.csv",
        mime="text/csv",
    )

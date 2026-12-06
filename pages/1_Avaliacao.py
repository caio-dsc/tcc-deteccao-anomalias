"""Página de avaliação dos detectores com conjunto de teste comum."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.detectors import (
    detect_iqr,
    detect_moving_average,
    detect_zscore_rolling,
)
from src.injection import inject_anomalies
from src.metrics import (
    confusion_counts,
    false_positive_rate,
    f1_score,
    precision,
    recall,
)

DATA_PATH = Path("data/processed/consumo_diario.csv")
CALIBRATION_FRACTION = 0.4
MAX_WINDOW = 60

st.set_page_config(
    page_title="Avaliação dos Detectores",
    page_icon="📊",
    layout="wide",
)

st.title("Avaliação experimental dos detectores")
st.caption(
    "As anomalias são inseridas somente no período de teste. "
    "Todos os métodos são avaliados nas mesmas observações."
)

if not DATA_PATH.is_file():
    st.error(
        f"Arquivo não encontrado: {DATA_PATH}. Execute python process_data.py primeiro."
    )
    st.stop()


@st.cache_data
def load_data(path: str, modified_time: float) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"date", "consumption_kwh", "data_quality"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(
            f"CSV sem colunas obrigatórias: {', '.join(missing)}"
        )
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["consumption_kwh"] = pd.to_numeric(
        data["consumption_kwh"], errors="coerce"
    )
    if data["date"].isna().any():
        raise ValueError("O CSV contém datas inválidas.")
    return data.sort_values("date").reset_index(drop=True)


def evaluate(y_true: pd.Series, y_pred: pd.Series) -> dict:
    counts = confusion_counts(y_true, y_pred)
    p = precision(counts["tp"], counts["fp"])
    r = recall(counts["tp"], counts["fn"])
    return {
        **counts,
        "precision": p,
        "recall": r,
        "f1": f1_score(p, r),
        "fpr": false_positive_rate(counts["fp"], counts["tn"]),
    }


try:
    data = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except (OSError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Falha ao carregar os dados: {exc}")
    st.stop()

complete = data.loc[data["data_quality"].eq("complete")].copy()
complete = complete.dropna(subset=["consumption_kwh"]).reset_index(drop=True)

if len(complete) <= MAX_WINDOW + 5:
    st.error(
        f"A avaliação requer mais de {MAX_WINDOW + 5} dias completos. "
        f"Foram encontrados {len(complete)}."
    )
    st.stop()

# ------------------------- CONTROLES -------------------------
with st.sidebar:
    st.header("Experimento")
    n_anomalies = st.slider(
        "Quantidade de anomalias",
        min_value=5,
        max_value=min(100, len(complete) - MAX_WINDOW - 1),
        value=min(40, len(complete) - MAX_WINDOW - 1),
    )
    spike_ratio = st.slider(
        "Proporção de picos",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
    )
    seed = st.number_input(
        "Semente aleatória",
        min_value=0,
        max_value=2_147_483_647,
        value=42,
        step=1,
    )
    intensity = st.selectbox("Intensidade", ["moderate", "strong"])

    st.subheader("Parâmetros dos métodos")
    z_window = st.slider("Z-score: janela", 3, MAX_WINDOW, 30)
    z_threshold = st.slider("Z-score: limiar", 1.0, 5.0, 3.0, 0.1)
    iqr_k = st.slider("IQR: fator k", 0.5, 3.0, 1.5, 0.1)
    ma_window = st.slider("Média móvel: janela", 3, MAX_WINDOW, 30)
    ma_threshold = st.slider(
        "Média móvel: limiar relativo", 0.10, 1.00, 0.30, 0.05
    )
    run = st.button("Executar avaliação", type="primary")

calibration_size = max(
    MAX_WINDOW,
    int(np.ceil(len(complete) * CALIBRATION_FRACTION)),
)
if calibration_size >= len(complete):
    st.error("Não há observações suficientes para separar calibração e teste.")
    st.stop()

calibration = complete.iloc[:calibration_size].copy()
evaluation_base = complete.iloc[calibration_size:].copy()

st.subheader("Protocolo experimental")
c1, c2, c3 = st.columns(3)
c1.metric("Dias completos", len(complete))
c2.metric("Calibração inicial", len(calibration))
c3.metric("Período de teste", len(evaluation_base))
st.caption(
    "A divisão é cronológica: os primeiros 40% dos dias completos (respeitando "
    "o mínimo de 60 observações) são usados como calibração; os dias restantes "
    "formam o teste. O IQR usa somente a calibração. Z-score e média móvel usam "
    "o histórico original sem anomalias e somente observações anteriores à data avaliada."
)

if not run:
    st.info("Configure os parâmetros e clique em Executar avaliação.")
    st.stop()

try:
    test = inject_anomalies(
        evaluation_base,
        n=int(n_anomalies),
        spike_ratio=float(spike_ratio),
        seed=int(seed),
        min_index=0,
        intensity=intensity,
    )

    z_result = detect_zscore_rolling(
        test,
        window=int(z_window),
        threshold=float(z_threshold),
        reference_df=complete,
    )
    iqr_result = detect_iqr(
        test,
        k=float(iqr_k),
        reference_df=calibration,
    )
    ma_result = detect_moving_average(
        test,
        window=int(ma_window),
        rel_threshold=float(ma_threshold),
        reference_df=complete,
    )
except (TypeError, ValueError) as exc:
    st.error(f"Não foi possível executar a avaliação: {exc}")
    st.stop()

y_true = test["label"].astype(bool)
rows = []
predictions = {
    "Z-score móvel": z_result["anomaly_zscore"],
    "IQR": iqr_result["anomaly_iqr"],
    "Média móvel": ma_result["anomaly_ma"],
}
for method, prediction in predictions.items():
    metrics = evaluate(y_true, prediction)
    rows.append(
        {
            "Método": method,
            "Observações avaliadas": len(test),
            "Anomalias inseridas": int(y_true.sum()),
            **metrics,
        }
    )

results = pd.DataFrame(rows)
display = results[
    [
        "Método",
        "Observações avaliadas",
        "Anomalias inseridas",
        "tp",
        "fp",
        "tn",
        "fn",
        "precision",
        "recall",
        "f1",
        "fpr",
    ]
].copy()
for column in ("precision", "recall", "f1", "fpr"):
    display[column] = (display[column] * 100).round(2)

st.subheader("Resultados no conjunto comum de teste")
st.dataframe(
    display.rename(
        columns={
            "tp": "VP",
            "fp": "FP",
            "tn": "VN",
            "fn": "FN",
            "precision": "Precisão (%)",
            "recall": "Revocação (%)",
            "f1": "F1-score (%)",
            "fpr": "FPR (%)",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=results["Método"],
        y=results["f1"] * 100,
        name="F1-score",
    )
)
fig.update_layout(
    title="Comparação do F1-score",
    yaxis_title="F1-score (%)",
    yaxis_range=[0, 100],
    height=360,
    margin=dict(l=10, r=10, t=50, b=10),
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("Matrizes de confusão"):
    for _, row in results.iterrows():
        st.markdown(f"**{row['Método']}**")
        matrix = pd.DataFrame(
            {
                "Previsto: anomalia": [int(row["tp"]), int(row["fp"])],
                "Previsto: normal": [int(row["fn"]), int(row["tn"])],
            },
            index=["Real: anomalia", "Real: normal"],
        )
        st.dataframe(matrix, use_container_width=True)

injected = test.loc[test["label"].eq(1), ["date", "consumption_kwh", "injected_type"]]
st.subheader("Anomalias inseridas")
st.dataframe(injected, use_container_width=True, hide_index=True)

st.download_button(
    "Baixar métricas em CSV",
    data=results.to_csv(index=False).encode("utf-8"),
    file_name="avaliacao_detectores.csv",
    mime="text/csv",
)

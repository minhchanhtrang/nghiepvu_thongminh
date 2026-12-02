import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from engine import predict_latest

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data" / "stocks"
MODEL_DIR = APP_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METRICS_PATH = MODEL_DIR / "training_metrics.json"

st.set_page_config(page_title="Dự đoán xu hướng chứng khoán", page_icon="📈", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#132a27; --muted:#617672; --line:#dce8e2; --paper:#f6f8f5; }
.stApp { background:var(--paper); color:var(--ink); font-family:'DM Sans',sans-serif; }
.block-container { max-width:1250px; padding-top:1.4rem; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:var(--ink); }
.forecast-card { background:white; border:1px solid var(--line); border-radius:20px; padding:24px 26px; min-height:220px; }
.forecast-label { color:#617672; font-size:.8rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; }
.forecast-value { font:700 2rem 'Space Grotesk',sans-serif; margin:12px 0 8px; }
.forecast-meta { color:#617672; font-size:.95rem; }
.summary-card { background:white; border:1px solid var(--line); border-radius:16px; padding:18px 20px; min-height:95px; }
.summary-label { color:#617672; font-size:.8rem; }
.summary-value { color:#132a27; font:700 1.35rem 'Space Grotesk',sans-serif; margin-top:8px; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#102f28 0%,#164636 100%); border-right:1px solid #244d40; }
[data-testid="stSidebar"] > div:first-child { padding-top:1.6rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color:#dcebe4; }
.sidebar-brand { display:flex; align-items:center; gap:12px; padding:8px 4px 24px; }
.brand-mark { width:42px; height:42px; border-radius:13px; display:flex; align-items:center; justify-content:center; background:#247b5c; color:white; font-size:1.3rem; }
.brand-name { color:white; font:700 1rem 'Space Grotesk',sans-serif; letter-spacing:.04em; }
.brand-subtitle { color:#9dc5b3; font-size:.65rem; letter-spacing:.12em; margin-top:3px; }
.sidebar-section { color:#84ad9a; font-size:.7rem; font-weight:700; letter-spacing:.14em; margin:8px 4px 10px; }
[data-testid="stSidebar"] .stButton button { min-height:46px; border-radius:12px; text-align:left; justify-content:flex-start; padding-left:14px; font-weight:650; transition:all .16s ease; }
[data-testid="stSidebar"] .stButton button[kind="primary"] { color:white; background:linear-gradient(105deg,#21815f,#2a9a70); border:1px solid #41a47c; box-shadow:0 6px 18px #091d1740; }
[data-testid="stSidebar"] .stButton button[kind="secondary"] { color:#d2e3db; background:transparent; border:1px solid transparent; }
[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover { color:white; background:#ffffff12; border-color:#ffffff20; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_model(file_stamp: int) -> dict:
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metrics(file_stamp: int) -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def load_price_history(ticker: str) -> pd.DataFrame:
    source = pd.read_csv(DATA_DIR / f"{ticker}.csv")
    columns = {str(column).strip().lower(): column for column in source.columns}
    dates = pd.to_datetime(source[columns["date"]], errors="coerce")
    closes = pd.to_numeric(source[columns["close"]], errors="coerce")
    history = pd.DataFrame({"Ngày": dates, "Giá đóng cửa": closes}).dropna()
    return history.sort_values("Ngày").tail(120)


if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error("Chưa có model đã huấn luyện. Chạy `python train.py` trong thư mục NghiepVu_ThongMinh trước.")
    st.stop()

bundle = load_model(MODEL_PATH.stat().st_mtime_ns)
training = load_metrics(METRICS_PATH.stat().st_mtime_ns)
datasets = {path.stem.upper(): path.read_bytes() for path in sorted(DATA_DIR.glob("*.csv"))}

try:
    predictions = predict_latest(bundle["model"], datasets)
except Exception as error:
    st.error(f"Không thể dự đoán từ dữ liệu cổ phiếu: {error}")
    st.stop()

if "active_page" not in st.session_state:
    st.session_state.active_page = "Dự đoán"

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="brand-mark">↗</div>
      <div><div class="brand-name">STOCK TREND</div><div class="brand-subtitle">VN MARKET FORECAST</div></div>
    </div>
    <div class="sidebar-section">ĐIỀU HƯỚNG</div>
    """, unsafe_allow_html=True)
    if st.button("📈   Dự đoán", key="nav_prediction", type="primary" if st.session_state.active_page == "Dự đoán" else "secondary", use_container_width=True):
        st.session_state.active_page = "Dự đoán"
        st.rerun()
    if st.button("▦   Dashboard", key="nav_dashboard", type="primary" if st.session_state.active_page == "Dashboard" else "secondary", use_container_width=True):
        st.session_state.active_page = "Dashboard"
        st.rerun()

page = st.session_state.active_page

if page == "Dự đoán":
    st.title("Dự đoán xu hướng chứng khoán")
    st.caption("Chọn mã cổ phiếu để xem xu hướng dự báo trong 20 phiên giao dịch tiếp theo.")
    tickers = sorted(predictions)
    ticker = st.selectbox("Mã cổ phiếu", tickers)
    prediction = predictions[ticker]
    trend_colors = {"Tăng": "#16835d", "Đi ngang": "#b07a12", "Giảm": "#c34e4e"}
    trend_color = trend_colors.get(prediction["trend"], "#132a27")

    left, right = st.columns([1, 1.15])
    with left:
        st.markdown(f"""
        <div class="forecast-card">
          <div class="forecast-label">Xu hướng dự đoán · {ticker} · T+20</div>
          <div class="forecast-value" style="color:{trend_color}">{prediction['trend']}</div>
          <div class="forecast-meta">Giá đóng cửa: {prediction['close']:,.2f}</div>
          <div class="forecast-meta">Dữ liệu đến ngày: {prediction['date']}</div>
        </div>
        """, unsafe_allow_html=True)
    with right:
        st.markdown("#### Giá đóng cửa · 120 phiên gần nhất")
        history = load_price_history(ticker)
        st.line_chart(history.set_index("Ngày"), color="#19805f", height=260)

    st.markdown("### Dự báo các mã trong bộ dữ liệu")
    rows = [{
        "Mã cổ phiếu": code,
        "Ngày dữ liệu": item["date"],
        "Giá đóng cửa": item["close"],
        "Xu hướng T+20": item["trend"],
        "Điểm model": max(item["scores"].values()),
    } for code, item in predictions.items()]
    table = pd.DataFrame(rows).sort_values("Mã cổ phiếu")
    st.dataframe(table.style.format({"Giá đóng cửa": "{:,.2f}", "Điểm model": "{:.3f}"}), hide_index=True, use_container_width=True)

else:
    st.title("Dashboard")
    st.caption("Tổng quan hiệu quả model, kết quả so sánh thuật toán và thông tin dữ liệu.")
    leader = training["models"]
    summary_columns = st.columns(3)
    summary_values = [
        ("Mã cổ phiếu/ETF", training["ticker_count"]),
        ("Model được chọn", training["champion"]),
        ("Macro F1 trung bình", f"{training['champion_macro_f1']:.3f}"),
    ]
    for column, (label, value) in zip(summary_columns, summary_values):
        column.markdown(f'<div class="summary-card"><div class="summary-label">{label}</div><div class="summary-value">{value}</div></div>', unsafe_allow_html=True)

    st.markdown("### So sánh thuật toán")
    chart_data = pd.DataFrame(leader)[["name", "macro_f1", "accuracy"]].set_index("name")
    st.bar_chart(chart_data, color=["#147354", "#87bba2"], height=300)
    display = pd.DataFrame(leader)[["name", "macro_f1", "macro_f1_std", "accuracy", "precision_macro", "recall_macro"]].rename(columns={
        "name": "Thuật toán", "macro_f1": "Macro F1 (TB)", "macro_f1_std": "Độ lệch F1", "accuracy": "Accuracy (TB)", "precision_macro": "Precision (fold cuối)", "recall_macro": "Recall (fold cuối)"
    })
    st.dataframe(display.style.format({column: "{:.3f}" for column in display.columns if column != "Thuật toán"}), hide_index=True, use_container_width=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("### Ma trận nhầm lẫn")
        selected = st.selectbox("Thuật toán", [item["name"] for item in leader])
        selected_result = next(item for item in leader if item["name"] == selected)
        cm = pd.DataFrame(selected_result["confusion"], index=["Thật: Giảm", "Thật: Đi ngang", "Thật: Tăng"], columns=["Đoán: Giảm", "Đoán: Đi ngang", "Đoán: Tăng"])
        st.dataframe(cm, use_container_width=True)
    with right:
        st.markdown("### Điểm dự đoán theo mã")
        score_ticker = st.selectbox("Mã xem điểm", sorted(predictions), key="dashboard_score_ticker")
        score_values = predictions[score_ticker]["scores"]
        scores = pd.DataFrame({"Xu hướng": list(score_values.keys()), "Điểm model": list(score_values.values())})
        st.bar_chart(scores.set_index("Xu hướng"), color="#19805f", height=220)

    st.markdown("### Dữ liệu & phương pháp")
    st.markdown(f"""
    - Dataset: **{training['ticker_count']} mã**, {training['sample_rows']:,} mẫu.
    - Giai đoạn: **{training['date_start']} đến {training['date_end']}**.
    - Nhãn: lợi suất T+20 < −5% là Giảm; > +5% là Tăng; còn lại là Đi ngang.
    - Đánh giá: 4 fold walk-forward theo ngày chung, gap 20 phiên.
    - Thuật toán: Decision Tree, SVM RBF, ANN/MLP, Random Forest, Logistic Regression.
    """)

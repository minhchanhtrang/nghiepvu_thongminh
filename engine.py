"""Panel training and evaluation for the standalone multi-stock course app."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HORIZON = 20
GAP_SESSIONS = 20
SVM_MAX_TRAIN_ROWS = 6000
CLASS_ORDER = [-1, 0, 1]
CLASS_NAMES = {-1: "Giảm", 0: "Đi ngang", 1: "Tăng"}
FEATURE_NAMES = [
    "RSI_14", "MACD", "MACD_Signal", "MACD_Hist", "BB_Width", "BB_PctB",
    "SMA_20_50_Ratio", "Dist_SMA20", "Dist_SMA50", "Abs_Change_14_Pct",
    "ROC_20", "HV_20",
]


def _read_csv(csv_bytes: bytes) -> pd.DataFrame:
    frame = pd.read_csv(BytesIO(csv_bytes))
    columns = {str(column).strip().lower(): column for column in frame.columns}
    if "date" not in columns or "close" not in columns:
        raise ValueError("Mỗi CSV cần có ít nhất hai cột Date và Close.")
    result = frame[[columns["date"], columns["close"]]].copy()
    result.columns = ["Date", "Close"]
    result["Date"] = pd.to_datetime(result["Date"], errors="coerce")
    result["Close"] = pd.to_numeric(result["Close"], errors="coerce")
    result = result.dropna().sort_values("Date").drop_duplicates("Date", keep="last")
    result = result.loc[result["Close"] > 0].reset_index(drop=True)
    if len(result) < 180:
        raise ValueError("Mỗi mã cần tối thiểu 180 phiên Date/Close hợp lệ.")
    return result


def _ema(values: np.ndarray, period: int) -> np.ndarray:
    result = np.empty(len(values), dtype=float)
    result[0] = values[0]
    alpha = 2.0 / (period + 1)
    for index in range(1, len(values)):
        result[index] = result[index - 1] + alpha * (values[index] - result[index - 1])
    return result


def _features_for_window(values: np.ndarray) -> np.ndarray:
    prices = np.asarray(values[-120:], dtype=float)
    if len(prices) < 60 or not np.isfinite(prices).all() or (prices <= 0).any():
        return np.full(len(FEATURE_NAMES), np.nan, dtype=np.float32)

    change = np.diff(prices)[-14:]
    gain, loss = np.maximum(change, 0).mean(), np.maximum(-change, 0).mean()
    rsi = 50.0 if gain == loss == 0 else (100.0 if loss == 0 else 100.0 - 100.0 / (1.0 + gain / loss))
    macd = (_ema(prices, 12) - _ema(prices, 26)) / prices * 100.0
    signal = _ema(macd, 9)[-1]
    sma20, sma50 = prices[-20:].mean(), prices[-50:].mean()
    std20 = prices[-20:].std(ddof=0)
    return np.asarray([
        rsi, macd[-1], signal, macd[-1] - signal,
        4.0 * std20 / sma20,
        0.5 if std20 == 0 else (prices[-1] - (sma20 - 2.0 * std20)) / (4.0 * std20),
        sma20 / sma50, prices[-1] / sma20 - 1.0, prices[-1] / sma50 - 1.0,
        np.abs(change).mean() / prices[-1] * 100.0,
        (prices[-1] / prices[-21] - 1.0) * 100.0,
        np.diff(np.log(prices))[-20:].std(ddof=1) * np.sqrt(252.0) * 100.0,
    ], dtype=np.float32)


def _one_ticker(ticker: str, csv_bytes: bytes) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    market = _read_csv(csv_bytes)
    closes = market["Close"].to_numpy(dtype=float)
    features = np.asarray([
        _features_for_window(closes[max(0, index - 119):index + 1])
        for index in range(len(closes))
    ], dtype=np.float32)
    future_return = market["Close"].shift(-HORIZON) / market["Close"] - 1.0
    label = np.select([future_return < -0.05, future_return > 0.05], [-1, 1], default=0).astype(int)
    valid = np.isfinite(features).all(axis=1) & future_return.notna().to_numpy()

    rows = market.loc[valid, ["Date", "Close"]].copy().reset_index(drop=True)
    rows.insert(1, "Ticker", ticker)
    latest = {
        "ticker": ticker,
        "date": market["Date"].iloc[-1].strftime("%Y-%m-%d"),
        "close": float(market["Close"].iloc[-1]),
        "features": _features_for_window(closes),
        "bars": int(len(market)),
    }
    return rows, features[valid], label[valid], latest


def _models() -> dict[str, object]:
    return {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, class_weight="balanced", random_state=42),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=42)),
        "ANN (MLP)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.01, max_iter=120, early_stopping=True, n_iter_no_change=10, random_state=42)),
        "Random Forest": RandomForestClassifier(n_estimators=160, max_depth=8, min_samples_leaf=10, max_features="sqrt", class_weight="balanced", n_jobs=-1, random_state=42),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2500, class_weight="balanced", random_state=42)),
    }


def _fit(name: str, prototype: object, X: np.ndarray, y: np.ndarray) -> object:
    model = clone(prototype)
    if name == "SVM (RBF)" and len(y) > SVM_MAX_TRAIN_ROWS:
        sampler = StratifiedShuffleSplit(n_splits=1, train_size=SVM_MAX_TRAIN_ROWS, random_state=42)
        selected, _ = next(sampler.split(X, y))
        X, y = X[selected], y[selected]
    model.fit(X, y)
    return model


def train_and_evaluate(datasets: dict[str, bytes]) -> tuple[object, dict]:
    if not datasets:
        raise ValueError("Không tìm thấy dataset CSV nào.")

    row_frames, feature_parts, label_parts, latest_by_ticker = [], [], [], {}
    for ticker, csv_bytes in sorted(datasets.items()):
        rows, features, labels, latest = _one_ticker(ticker, csv_bytes)
        row_frames.append(rows)
        feature_parts.append(features)
        label_parts.append(labels)
        latest_by_ticker[ticker] = latest

    samples = pd.concat(row_frames, ignore_index=True)
    X = np.concatenate(feature_parts, axis=0)
    y = np.concatenate(label_parts, axis=0)
    dates = pd.to_datetime(samples["Date"]).to_numpy(dtype="datetime64[ns]")
    unique_dates = np.unique(dates)
    splitter = TimeSeriesSplit(n_splits=4, gap=GAP_SESSIONS)
    folds = list(splitter.split(unique_dates))
    if len(folds) != 4:
        raise ValueError("Không tạo đủ 4 fold theo thời gian.")

    results = []
    fold_periods = []
    champion_name, champion_prototype, champion_score = "", None, -1.0
    for name, prototype in _models().items():
        fold_f1, fold_accuracy = [], []
        total_confusion = np.zeros((3, 3), dtype=int)
        last_truth = last_prediction = None
        for train_dates_idx, valid_dates_idx in folds:
            train_dates = unique_dates[train_dates_idx]
            valid_dates = unique_dates[valid_dates_idx]
            train_mask = np.isin(dates, train_dates)
            valid_mask = np.isin(dates, valid_dates)
            model = _fit(name, prototype, X[train_mask], y[train_mask])
            predicted = model.predict(X[valid_mask])
            truth = y[valid_mask]
            fold_f1.append(float(f1_score(truth, predicted, labels=CLASS_ORDER, average="macro", zero_division=0)))
            fold_accuracy.append(float(accuracy_score(truth, predicted)))
            total_confusion += confusion_matrix(truth, predicted, labels=CLASS_ORDER)
            last_truth, last_prediction = truth, predicted
            if name == next(iter(_models())):
                fold_periods.append({
                    "train_end": pd.Timestamp(train_dates[-1]).strftime("%Y-%m-%d"),
                    "validation_start": pd.Timestamp(valid_dates[0]).strftime("%Y-%m-%d"),
                    "validation_end": pd.Timestamp(valid_dates[-1]).strftime("%Y-%m-%d"),
                })

        mean_f1 = float(np.mean(fold_f1))
        results.append({
            "name": name,
            "macro_f1": mean_f1,
            "macro_f1_std": float(np.std(fold_f1, ddof=0)),
            "accuracy": float(np.mean(fold_accuracy)),
            "precision_macro": float(precision_score(last_truth, last_prediction, labels=CLASS_ORDER, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(last_truth, last_prediction, labels=CLASS_ORDER, average="macro", zero_division=0)),
            "confusion": total_confusion.tolist(),
            "fold_scores": fold_f1,
        })
        if mean_f1 > champion_score:
            champion_name, champion_prototype, champion_score = name, prototype, mean_f1

    results.sort(key=lambda result: result["macro_f1"], reverse=True)
    model = _fit(champion_name, champion_prototype, X, y)
    report = {
        "champion": champion_name,
        "champion_macro_f1": champion_score,
        "models": results,
        "ticker_count": len(datasets),
        "sample_rows": int(len(samples)),
        "date_start": samples["Date"].min().strftime("%Y-%m-%d"),
        "date_end": samples["Date"].max().strftime("%Y-%m-%d"),
        "fold_periods": fold_periods,
        "feature_names": FEATURE_NAMES,
        "class_names": [CLASS_NAMES[label] for label in CLASS_ORDER],
        "horizon": HORIZON,
        "gap_sessions": GAP_SESSIONS,
        "svm_max_train_rows": SVM_MAX_TRAIN_ROWS,
    }
    return model, report


def predict_latest(model: object, datasets: dict[str, bytes]) -> dict:
    """Run inference only; this function never fits or updates the model."""
    predictions = {}
    classes = list(map(int, model.classes_ if hasattr(model, "classes_") else model[-1].classes_))
    for ticker, csv_bytes in sorted(datasets.items()):
        market = _read_csv(csv_bytes)
        features = _features_for_window(market["Close"].to_numpy(dtype=float)).reshape(1, -1)
        prediction = int(model.predict(features)[0])
        class_scores = model.predict_proba(features)[0]
        score_by_label = {label: float(class_scores[index]) for index, label in enumerate(classes)}
        predictions[ticker] = {
            "ticker": ticker,
            "date": market["Date"].iloc[-1].strftime("%Y-%m-%d"),
            "close": float(market["Close"].iloc[-1]),
            "label": prediction,
            "trend": CLASS_NAMES[prediction],
            "scores": {CLASS_NAMES[label]: score_by_label.get(label, 0.0) for label in CLASS_ORDER},
            "bars": int(len(market)),
        }
    return predictions

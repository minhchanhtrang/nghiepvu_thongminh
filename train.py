"""Train and compare models, then save a bundle for app.py to load."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

from engine import FEATURE_NAMES, HORIZON, train_and_evaluate

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "stocks"
MODEL_DIR = ROOT / "models"


def main() -> None:
    datasets = {path.stem.upper(): path.read_bytes() for path in sorted(DATA_DIR.glob("*.csv"))}
    if not datasets:
        raise SystemExit(f"Không tìm thấy CSV trong {DATA_DIR}")

    print(f"Đang benchmark 5 thuật toán trên {len(datasets)} mã...")
    model, report = train_and_evaluate(datasets)
    report["trained_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["model_file"] = "best_model.joblib"

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "model_name": report["champion"],
        "feature_names": FEATURE_NAMES,
        "horizon": HORIZON,
        "trained_at_utc": report["trained_at_utc"],
    }
    joblib.dump(bundle, MODEL_DIR / "best_model.joblib")
    (MODEL_DIR / "training_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Model được chọn: {report['champion']} (Macro F1={report['champion_macro_f1']:.3f})")
    print(f"Đã lưu: {MODEL_DIR / 'best_model.joblib'}")
    print(f"Đã lưu: {MODEL_DIR / 'training_metrics.json'}")


if __name__ == "__main__":
    main()

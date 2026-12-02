# TrendLab — Web dự đoán xu hướng cổ phiếu Việt Nam

Ứng dụng độc lập phân loại xu hướng T+20 cho nhiều mã cổ phiếu/ETF. Quy trình train và giao diện inference là hai bước riêng: `train.py` benchmark thuật toán và lưu model; `app.py` chỉ nạp model đã lưu để dự đoán, không huấn luyện.

## Cấu trúc project

```text
course_trend_app/
├── app.py                  # Giao diện dự báo, chỉ inference
├── engine.py               # Dùng chung: feature, train/evaluate, inference
├── train.py                # Chạy benchmark và lưu model
├── requirements.txt        # Thư viện Python
├── run_training.bat        # Train riêng trên Windows
├── run_app.bat             # Mở giao diện
├── data/
│   └── stocks/              # 33 CSV cổ phiếu/ETF, mỗi file là một mã
│       ├── ACB.csv
│       ├── FPT.csv
│       └── ...
└── models/                  # Được tạo sau khi chạy train.py
    ├── best_model.joblib
    └── training_metrics.json
```

## Chạy lần đầu trên Windows

1. Cài Python 3.10 trở lên.
2. Mở PowerShell tại thư mục `course_trend_app`.
3. Tạo và kích hoạt môi trường riêng:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Cài thư viện:

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Train và so sánh 5 thuật toán **một lần riêng**:

   ```powershell
   python train.py
   ```

   Hoặc chạy `run_training.bat`. Lệnh này tạo `models/best_model.joblib` và `models/training_metrics.json`.

6. Chạy giao diện sau khi train hoàn tất:

   ```powershell
   streamlit run app.py
   ```

   Hoặc chạy `run_app.bat`. App sẽ nạp model và metrics đã lưu; nó không gọi hàm train. Nếu chưa có file model, giao diện báo cần chạy `python train.py`.

## Cập nhật dữ liệu / model

Mỗi file dataset cần có cột `Date` và `Close`; có thể kèm Open, High, Low, Volume. Tên file được dùng làm mã. Có thể thêm/bỏ file CSV trong `data/stocks/`.

- CSV tải lên trong giao diện chỉ được dùng cho dự báo với model hiện có.
- Muốn model học dữ liệu mới hoặc cập nhật so sánh, chép CSV vào `data/stocks/` rồi chạy lại `python train.py`.
- Sau khi train, giao diện đọc lại `best_model.joblib` và `training_metrics.json`.

## Bài toán và đánh giá

Nhãn mỗi mã được tính từ Close hiện tại đến Close sau 20 phiên: dưới −5% là Giảm, trên +5% là Tăng, khoảng còn lại là Đi ngang. 12 feature gồm RSI, MACD, Bollinger Bands, SMA, ROC và biến động lịch sử.

Các model được so sánh trên cùng 4 fold walk-forward, chia theo ngày giao dịch chung của các mã, có gap 20 phiên: Decision Tree, SVM RBF, ANN/MLP, Random Forest và Logistic Regression. Chọn model tích hợp theo Macro F1 trung bình. SVM dùng tối đa 6.000 mẫu train mỗi fold để thời gian chạy hợp lý; model còn lại dùng toàn bộ tập train.

Dataset đi kèm là dữ liệu lịch sử và không tự cập nhật thị trường. Kết quả dùng cho bài tập học thuật, không phải khuyến nghị đầu tư.

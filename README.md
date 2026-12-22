# Fraud Detection Benchmark

**Benchmark Logistic Regression / Random Forest / LightGBM / XGBoost / MLP (TensorFlow) trên giao dịch thẻ trực tuyến (IEEE-CIS).**
Một baseline phát hiện gian lận có thể tái lập, đánh giá theo **chi phí** và **ngân sách duyệt tay**, không theo accuracy.

> **Câu hỏi nghiệp vụ:** nếu đội duyệt tay chỉ kiểm tra được 1–2% giao dịch mỗi ngày, mô hình nào bắt được nhiều tiền gian lận nhất, và để lọt bao nhiêu?

---

## Kết quả chính

> _Sẽ cập nhật sau tuần 5 khi có số thật trên tập test._

| Mô hình | PR-AUC | Recall @1% | Recall @2% | % tiền gian lận bắt được | Chi phí kỳ vọng |
| --- | --- | --- | --- | --- | --- |
| Ngẫu nhiên (sàn) | ~0,035 | – | – | – | – |
| Luật đơn giản | – | – | – | – | – |
| LR (trường gốc) | – | – | – | – | – |
| Logistic Regression | – | – | – | – | – |
| Random Forest | – | – | – | – | – |
| LightGBM | – | – | – | – | – |
| XGBoost | – | – | – | – | – |
| MLP (Keras) | – | – | – | – | – |

Tất cả chỉ số báo cáo dạng trung bình ± độ lệch chuẩn qua 5 seed.

---

## Điểm khác với notebook Kaggle thông thường

- **Chia tập theo thời gian**: ~4 tháng đầu train, tháng 5 validation, tháng 6 test (chỉ mở một lần).
- **Đặc trưng chỉ nhìn về quá khứ**: mọi đặc trưng tại thời điểm *t* chỉ dùng giao dịch trước *t*, có unit test chống rò rỉ.
- **Ngưỡng theo chi phí**, không mặc định 0,5:

  $$\text{Cost} = \sum_{i \in FN} \text{amount}_i + c \cdot (TP + FP)$$

- **Ablation bỏ `uid`** để kiểm tra mô hình học hành vi hay chỉ nhận ra tài khoản đã bị gắn nhãn.

---

## Dữ liệu

[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/) (Vesta, Kaggle): 590.540 giao dịch, ~3,5% gian lận.
Chỉ dùng `train_transaction.csv` và `train_identity.csv`.

Repo **không chứa dữ liệu**. Bạn cần chấp nhận điều lệ cuộc thi trên Kaggle rồi tải về:

```bash
kaggle competitions download -c ieee-fraud-detection -p data/raw
unzip data/raw/ieee-fraud-detection.zip -d data/raw
```

---

## Cài đặt

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy lại toàn bộ pipeline

```bash
python scripts/run_all.py --config configs/config.yaml
```

> _Script sẽ được bổ sung dần theo kế hoạch tuần._

---

## Cấu trúc thư mục

```
fraud-detection/
├── configs/              # File cấu hình (đường dẫn, chia tập, seed, chi phí...)
│   └── config.yaml
├── data/                 # KHÔNG commit — tải từ Kaggle
│   ├── raw/              # CSV gốc
│   ├── interim/          # Dữ liệu đã ghép, làm sạch
│   └── processed/        # Ma trận đặc trưng (Parquet)
├── docs/                 # Kế hoạch, từ điển dữ liệu, quyết định thiết kế
│   └── journal/          # Nhật ký tuần (5 dòng/tuần)
├── experiments/
│   └── experiment_log.csv  # Nhật ký thí nghiệm: thời điểm, commit, cấu hình, seed, kết quả
├── models/               # Model đã huấn luyện (không commit)
├── notebooks/            # EDA, phân tích lỗi, SHAP
├── reports/
│   ├── figures/          # Đường PR, đường chi phí, biểu đồ hiệu chỉnh...
│   └── tables/           # Bảng benchmark, phân khúc, ablation (CSV)
├── scripts/              # Điểm vào chạy pipeline (nạp dữ liệu, train, evaluate)
├── src/fraud_detection/  # Mã nguồn chính
│   ├── data/             # Nạp, ghép, làm sạch, tạo khóa uid, chia tập
│   ├── features/         # 5 nhóm đặc trưng: số tiền, tốc độ, mới lạ, thời gian, tần suất
│   ├── models/           # Giao diện chung fit / predict_proba, LR, RF, LightGBM, XGBoost, MLP (Keras), mốc tham chiếu
│   └── evaluation/       # Chỉ số, hàm chi phí, chọn ngưỡng, calibration
└── tests/                # Unit test, gồm test chống rò rỉ thời gian
```

---

## Kế hoạch (6 tuần)

| Tuần | Giai đoạn | Đầu ra |
| --- | --- | --- |
| 0,5 | Setup | Môi trường, tải dữ liệu, khung repo |
| 1 | EDA | Notebook EDA, từ điển dữ liệu, kiểm tra `uid` |
| 2 | Kỹ thuật đặc trưng | ≥20 đặc trưng, unit test chống rò rỉ, file Parquet |
| 3 | Cài đặt mô hình | Khung benchmark đầu–cuối (5 mô hình), bảng kết quả đầu tiên |
| 4 | Đánh giá & tinh chỉnh | Benchmark 5 mô hình × ≥3 cấu hình × 5 seed, chọn ngưỡng theo chi phí |
| 5 | Phân tích lỗi | SHAP, phân khúc, ablation, kiểm tra tái lập |
| 6 | Báo cáo & portfolio | Báo cáo kỹ thuật, README case study, video demo |

Chi tiết: [docs/Tổng quan đề tài Fraud Detection Benchmark – Tab 1.md](docs/Tổng%20quan%20đề%20tài%20Fraud%20Detection%20Benchmark%20–%20Tab%201.md)

---

## Checklist tự review

- [ ] Đặc trưng mới có dùng thông tin của chính giao dịch đó hoặc giao dịch sau nó không?
- [ ] Thống kê dùng để mã hóa/chuẩn hóa chỉ tính trên tập train?
- [ ] SMOTE/undersampling không áp lên validation/test?
- [ ] Ngưỡng chọn trên validation rồi giữ nguyên cho test?
- [ ] Không có đường dẫn hoặc tham số viết cứng trong code?
- [ ] Kết quả mới đã ghi vào `experiments/experiment_log.csv` kèm mã commit?

---

## Hạn chế đã biết

- Nhãn `isFraud` dựa trên chargeback: có độ trễ, có nhiễu, và lan theo tài khoản.
- Không có mã khách hàng: khóa `uid` là xấp xỉ (`card1` + `addr1` + ngày mở thẻ suy từ `D1`).
- `TransactionDT` là thời gian tương đối; chi phí duyệt tay là giả định, có phân tích độ nhạy.
- Không so sánh với leaderboard Kaggle (cách chia tập khác).

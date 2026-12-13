# Hợp đồng dữ liệu Đợt 1 -> Đợt 2 (Bàn giao Phan Đình Nguyên 1 & Phan Đình Nguyên 2)

Tài liệu này mô tả cấu trúc các sản phẩm bàn giao từ **Đợt 1 (Phan Đình Nguyên)** để **Người 3 (ML Model)**, **Người 4 (Backend Scoring)** và **Người 5 (Streamlit UI)** tích hợp trực tiếp mà không phải làm sạch hay biến đổi lại dữ liệu gốc.

---

## 1. Danh sách sản phẩm bàn giao

| Sản phẩm | Người phụ trách | Mô tả |
|---|---|---|
| `orders_clean.csv` | Phan Đình Nguyên 1 | 94.928 đơn hàng đã lọc (`delivered`, đủ 5 mốc thời gian, `0 <= prep_days <= 30`) và chuẩn hóa nhãn `is_late` theo `date-only` (tránh gán nhãn oan **1.279 đơn**). |
| `cleaning_log.csv` | Phan Đình Nguyên 1 | Nhật ký chi tiết số dòng giữ lại / bị loại qua từng bước lọc dữ liệu. |
| `eda/*` | Phan Đình Nguyên 1 | Các file thống kê (`eda_overview.json`, `eda_by_month.csv`, `eda_by_state.csv`, `eda_by_boleto.csv`, `eda_by_review_score.csv`, `eda_review_summary.csv`) và 4 biểu đồ PNG sẵn sàng hiển thị lên **Tab 1** của Streamlit. |
| `features.py` | Phan Đình Nguyên 2 | Module tạo đặc trưng chuẩn, hàm tính `seller_hist_rate` chống leakage và hàm `transform_single_order()` cho **Tab 3** và `scoring.py`. |
| `dataset_ready.csv` | Phan Đình Nguyên 2 | **Dữ liệu chuẩn truyền đúng 1 lần** gồm 94.928 dòng x 48 cột (15 cột metadata + 32 đặc trưng số ML không có NaN + 1 cột nhãn `is_late`). |
| `reference_stats.json` | Phan Đình Nguyên 2 | Bảng tra cứu tọa độ zip/bang, tỷ lệ trễ lịch sử mới nhất của seller và trung vị đặc trưng để `transform_single_order()` chạy tức thì mà không cần đọc lại `archive.zip`. |
| `run_pipeline.py` | Phan Đình Nguyên 1 + 2 | Script chạy lại toàn bộ Đợt 1 và chạy 6 bài kiểm định tự động (bao gồm chứng minh chống leakage). |

---

## 2. Cấu trúc cột của `dataset_ready.csv`

### A. Cột Metadata & Chia tập (`META_COLS`, 15 cột — KHÔNG đưa vào `X` huấn luyện)
- `order_id`, `customer_id`, `primary_seller_id`: khóa định danh đơn hàng / khách / người bán chính.
- `order_purchase_timestamp`, `order_approved_at`, `order_delivered_carrier_date`, `shipping_limit_date`: các mốc thời gian tiền bàn giao & bàn giao. File đã được sắp xếp sẵn tăng dần theo `order_delivered_carrier_date`.
- `purchase_month_str` (`YYYY-MM`), `purchase_quarter` (`YYYYQ#`), `carrier_quarter` (`YYYYQ#`): hỗ trợ chia thời gian 80/20 + val 15% và đánh giá trượt 4 quý (`2017Q4` – `2018Q3`).
- `customer_state`, `seller_state`, `payment_type`, `product_category_english`: thông tin hiển thị cho bảng cảnh báo CSKH & lọc UI.
- `review_score`: điểm đánh giá khách hàng (có 632 đơn không để lại đánh giá nên là `NaN` — chỉ dùng cho **Người 4** mô phỏng độ nhạy giảm 1–2 sao, **KHÔNG đưa vào mô hình dự đoán**).

### B. 32 đặc trưng ML (`FEATURE_COLS` trong `features.py` — 100% dạng số, 0 NaN, 0 Leakage)

| Nhóm | Tên cột | Ý nghĩa |
|---|---|---|
| **Thời gian & SLA** | `prep_days` | `(order_delivered_carrier_date - order_approved_at)` tính theo ngày (`[0, 30]`). |
| | `approval_days` | `(order_approved_at - order_purchase_timestamp)` tính theo ngày. |
| | `est_days` | `(order_estimated_delivery_date - order_purchase_timestamp)` tính theo ngày. **Là đặc trưng duy nhất dẫn xuất từ ngày dự kiến**, giúp Ablation giữ/bỏ `est_days` của Người 3 hoàn toàn sạch. |
| | `carrier_late` | `1` nếu bàn giao cho vận chuyển sau `shipping_limit_date` (gộp theo `min`), ngược lại `0`. |
| | `carrier_delay_vs_limit_days` | Số ngày bàn giao trễ (+) hoặc sớm (-) so với `shipping_limit_date`. |
| | `purchase_month`, `purchase_dow`, `purchase_hour`, `carrier_dow` | Đặc trưng lịch đặt hàng và ngày bàn giao trong tuần. |
| | `is_weekend_purchase`, `is_q4_peak` | Cờ đặt hàng cuối tuần và mùa cao điểm Tháng 11–12. |
| **Địa lý & Haversine** | `dist_km` | Khoảng cách Haversine (km) giữa khách hàng và seller (nếu multi-seller lấy max bottleneck; lọc tọa độ ngoài biên Brazil). |
| | `same_state` | `1` nếu toàn bộ seller cùng bang với khách hàng. |
| | `cust_is_sp`, `cust_is_rj`, `cust_is_north_northeast`, `seller_is_sp` | Các chỉ báo vùng trọng điểm logistics & vùng rủi ro trễ cao. |
| **Đơn hàng & Multi-seller** | `n_items`, `n_sellers`, `multi_seller` | Số sản phẩm, số người bán và cờ đơn nhiều người bán (`n_sellers > 1`). |
| | `total_price`, `total_freight`, `freight_ratio` | Giá trị hàng, cước vận chuyển và tỷ trọng phí vận chuyển. |
| | `total_weight_g`, `total_volume_cm3` | Tổng khối lượng (g) và thể tích kiện hàng (cm³). |
| **Thanh toán & Boleto** | `boleto` | `1` nếu thanh toán bằng Boleto, ngược lại `0` (dùng trực tiếp cho Ablation có/không `boleto`). |
| | `payment_installments`, `payment_value`, `payment_count` | Số kỳ trả góp tối đa, tổng tiền thanh toán và số lượt thanh toán. |
| **Lịch sử Seller (Chống Leakage)** | `seller_hist_rate` | Tỷ lệ trễ lịch sử của seller chỉ tính trên các đơn **đã giao xong trước thời điểm bàn giao hiện tại** và có **>= 5 đơn**; nếu `< 5` đơn dùng tỷ lệ trễ lịch sử toàn sàn tính chặt trước thời điểm bàn giao (causal prior). |
| | `seller_hist_n` | Số đơn hoàn tất trước thời điểm bàn giao của seller. |
| | `seller_has_history` | `1` nếu seller đủ `>= 5` đơn lịch sử hoàn tất trước bàn giao, ngược lại `0`. |

### C. Nhãn mục tiêu (`TARGET_COL`)
- `is_late`: `1` nếu `date(order_delivered_customer_date) > date(order_estimated_delivery_date)`, ngược lại `0` (tỷ lệ trễ chuẩn toàn tập: **6,73%** — 6.389 / 94.928 đơn).

---

## 3. Hướng dẫn tích hợp nhanh cho Đợt 2

### Cho Người 3 (ML Model Engine)
```python
import pandas as pd
from features import (
    FEATURE_COLS,
    FEATURE_COLS_NO_BOLETO,
    FEATURE_COLS_NO_EST_DAYS,
    TARGET_COL,
)

df = pd.read_csv("dataset_ready.csv", parse_dates=["order_delivered_carrier_date"])
df = df.sort_values("order_delivered_carrier_date").reset_index(drop=True)

X = df[FEATURE_COLS]
y = df[TARGET_COL]

# Ablation study:
X_no_boleto = df[FEATURE_COLS_NO_BOLETO]
X_no_est = df[FEATURE_COLS_NO_EST_DAYS]

# Đánh giá trượt 4 quý:
for q in ["2017Q4", "2018Q1", "2018Q2", "2018Q3"]:
    test_mask = df["carrier_quarter"] == q
    train_mask = df["carrier_quarter"] < q
```

### Cho Người 4 (`scoring.py`) & Người 5 (`app.py`)
```python
from features import FEATURE_COLS, FEATURE_LABELS_VI, transform_single_order

# Chuyển đổi 1 đơn mới từ Form Tab 3 thành DataFrame đúng thứ tự FEATURE_COLS:
X_one = transform_single_order({
    "prep_days": 5.5,
    "est_days": 16.0,
    "carrier_late": 1,
    "customer_state": "RJ",
    "seller_state": "SP",
    "payment_type": "boleto",
    "total_price": 180.0,
    "total_freight": 25.0,
    "n_items": 2,
    "multi_seller": 0,
    "seller_hist_rate": 0.14,  # hoặc truyền "seller_id" để tự tra cứu lịch sử
})

# Dự đoán xác suất trễ bằng model.pkl của Người 3:
# prob = model.predict_proba(X_one[model_feature_cols])[0, 1]
```

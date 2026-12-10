# Phishing URL Detection

Dự án phân loại URL thành `Legitimate` (`0`) hoặc `Phishing` (`1`) bằng 24 đặc trưng lexical/structural. Ứng dụng phân tích chuỗi URL; không truy cập website đích, gửi HTTP request hay tra cứu DNS.

## Dataset và nhãn

Phiên bản source hiện tại đọc `data/raw/dataset2.csv`, với cột `URL` và `Label`. Quy ước trong code là `0 = Legitimate`, `1 = Phishing`; preprocessing loại URL không hợp lệ, nhãn ngoài `{0, 1}`, URL trùng và URL có nhãn mâu thuẫn.

Nguồn và giấy phép `dataset2.csv` chưa được xác nhận trong tài liệu hiện có. Hãy xác minh quyền sử dụng/phân phối với nhà cung cấp dataset trước khi công khai hoặc tải dữ liệu lên. File CSV raw và các partition đều bị Git ignore.

## Cài đặt và chạy demo

Từ repository root, tạo môi trường Python theo nhu cầu rồi cài dependencies:

```powershell
python -m pip install -r requirements.txt
```

Demo Streamlit:

```powershell
python -m streamlit run notebooks/demo_app.py
```

Demo cần `models/demo_bundle.joblib`. Bundle không được đưa vào Git; để tạo lại, mở và chạy notebook `notebooks/05_model_evaluation.ipynb` theo hướng dẫn ở `notebooks/README.md`. Notebook có các cell ghi báo cáo/bundle. Final Test mặc định chưa chạy (`RUN_FINAL_TEST = False`).

## Quy trình ML

- `src/preprocessing.py`: làm sạch URL/nhãn và lấy registered domain để chia nhóm.
- `src/feature_extraction.py`: extractor duy nhất dùng chung cho notebook và demo, tạo 24 feature.
- `src/modeling.py`: pipeline Random Forest, Logistic Regression và KNN.
- `src/evaluation.py`: metric phishing và quy tắc chọn model.
- `src/train/export_partitions.py`: chia fit/validation/test theo registered domain, ghi manifest và hash.
- `notebooks/00_eda.ipynb` đến `05_model_evaluation.ipynb`: EDA, feature engineering, validation và tạo bundle.

Partitions, dataset raw và bundle được loại khỏi Git. Để tái tạo quy trình huấn luyện, cần cung cấp dataset ở đường dẫn trên và tạo partitions theo hướng dẫn trong notebook/tài liệu thay đổi.

## Kết quả hiện có

Các bảng được lưu trong `reports/tables/`. Báo cáo validation hiện ghi nhận Logistic Regression được chọn với F1 phishing khoảng `0.82344` (Random Forest `0.73766`, KNN `0.77906`). Đây là kết quả Validation; Final Test chưa được chạy. EDA trong `reports/tables/eda_structure_bias.csv` ghi nhận khác biệt cấu trúc URL giữa hai nhãn: URL phishing có `www`, path và query ít hơn URL legitimate trong tập dữ liệu này.

## Kiểm thử

```powershell
python -m pytest -q
```

## Cấu trúc

```text
.
├── data/                 # demo sample được giữ; raw CSV/partitions bị ignore
├── models/               # bundle demo bị ignore
├── notebooks/            # EDA, đánh giá và Streamlit demo
├── reports/              # báo cáo, bảng và biểu đồ
├── src/                  # preprocessing, features, models, evaluation
├── tests/
├── requirements.txt
├── requirements-lock.txt
└── pytest.ini
```

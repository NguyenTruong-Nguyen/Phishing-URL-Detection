# Phishing URL Detection

Dự án Machine Learning này phân loại URL thành hai lớp:

- `0`: Legitimate
- `1`: Phishing

Hệ thống trích xuất 24 đặc trưng lexical/structural trực tiếp từ chuỗi URL. Hệ thống chỉ phân tích chuỗi đầu vào: không truy cập website đích, không gửi HTTP request và không tra cứu DNS.

Ba mô hình được sử dụng là Random Forest, Logistic Regression và KNN.

## Dataset và nhãn

Source đọc dữ liệu từ `data/raw/dataset2.csv`. File CSV cần có hai cột `URL` (chuỗi URL) và `Label` (nhãn 0/1).

### Nguồn dữ liệu

- **Contributor:** Tandin Wangchuk
- **Dataset:** Phishing URL dataset
- **Repository:** Mendeley Data, Version 1
- **DOI:** [10.17632/3jddhy2f6s.1](https://doi.org/10.17632/3jddhy2f6s.1)
- **Giấy phép được công bố:** CC BY 4.0

File `dataset2.csv` local có 149.726 dòng thô. Sau bước làm sạch URL, nhãn và URL trùng, còn 129.754 dòng. SHA-256 local khớp giá trị được ghi trong manifest hiện tại (`fccce1a99282b3cd8a1fe08fa83350fe44f7afc4c8889a6d0a94ef9c4d7897e3`), nhưng chưa được đối chiếu độc lập với file tải xuống gốc. Vì vậy, provenance của file local chưa được xác minh độc lập.

Trước khi công khai hoặc phân phối lại CSV, hãy kiểm tra file nguồn và các điều khoản sử dụng, phân phối áp dụng.

### Làm sạch và giới hạn theo domain

Các bước làm sạch đưa dữ liệu từ 149.726 dòng thô xuống 129.754 dòng. Sau đó, thiết kế thực nghiệm giới hạn tối đa 200 URL cho mỗi registered domain (`max_per_domain = 200`), còn 81.798 dòng để chia partition. Giới hạn này nhằm giảm ảnh hưởng của các domain có quá nhiều URL và giúp phân phối giữa Validation và Test nhất quán hơn. 47.956 dòng chênh lệch giữa dữ liệu đã làm sạch và dữ liệu sau giới hạn domain không phải là các dòng bị loại do lỗi preprocessing.

Không phải toàn bộ 129.754 dòng đã làm sạch đều được dùng trong các partition hiện tại. Nhãn được giữ nguyên: `0 = Legitimate`, `1 = Phishing`.

## Chia dữ liệu

Các partition được nhóm theo registered domain bằng `StratifiedGroupKFold`. Phân tầng dựa trên tổ hợp nhãn và việc URL có path hay không. Cách chia này giữ các URL thuộc cùng registered domain trong một partition duy nhất; manifest hiện ghi `domain_overlap = 0`.

| Partition | Số URL | Tỷ lệ trên 81.798 dòng |
|---|---:|---:|
| Fit | 56.096 | 68,58% |
| Validation | 9.342 | 11,42% |
| Test | 16.360 | 20,00% |
| **Tổng sau giới hạn domain** | **81.798** | **100%** |

Test có nominal size 20%. Validation có nominal size 15% của phần còn lại sau khi tách Test; do chia theo fold và domain, tỷ lệ thực tế của Validation trong phần còn lại xấp xỉ 14,29%. Script thử tối đa 30 seed để chọn split có độ lệch phân phối thấp hơn. Seed ban đầu là 42 cho Test và 43 cho Validation; seed được chọn lần lượt là 45 và 69.

| Partition | Tỷ lệ Phishing |
|---|---:|
| Fit | 27,920% |
| Validation | 27,938% |
| Test | 27,922% |

Tỷ lệ URL có path trong từng partition nhất quán theo nhãn: 96,79% với Legitimate và 57,62% với Phishing. CSV raw và các partition được Git ignore, không đưa vào repository.

## Cài đặt và chạy demo

### Yêu cầu môi trường

- Python 3.14 (môi trường phát triển được ghi nhận: Python 3.14.7).
- Dependencies được khai báo trong `requirements.txt` và `requirements-lock.txt`.

Từ thư mục gốc của repository, cài dependencies:

```powershell
python -m pip install -r requirements.txt
```

### Chạy Streamlit

```powershell
python -m streamlit run notebooks/demo_app.py
```

Demo cần model bundle tại `models/demo_bundle.joblib`. Bundle không được đưa vào Git. Notebook `05_model_evaluation.ipynb` tạo bundle khi chạy các cell huấn luyện và đóng gói. Khi khởi động, ứng dụng kiểm tra thứ tự 24 đặc trưng, SHA-256 của `src/feature_extraction.py` và phiên bản scikit-learn; bundle không tương thích sẽ bị từ chối.

Ứng dụng hỗ trợ nhập một URL hoặc tải CSV để dự đoán hàng loạt. CSV đầu vào cần có cột `url`, hỗ trợ tối đa 50.000 dòng và có thể có thêm cột `label` để đối chiếu kết quả. File CSV mẫu nằm tại `data/demo/demo_urls.csv`. Demo chỉ suy luận trên chuỗi URL, không truy cập website hay thực hiện truy vấn mạng.

## Tái tạo quy trình huấn luyện

1. Đặt `dataset2.csv` tại `data/raw/dataset2.csv`.
2. Tạo partitions và manifest:

   ```powershell
   python -m src.train.export_partitions
   ```

   Script từ chối ghi đè các partition/output đã có, trừ khi được gọi với `--force`. Để tái tạo thiết kế hiện tại với giới hạn 200 URL mỗi domain, dùng:

   ```powershell
   python -m src.train.export_partitions --max-per-domain 200
   ```

3. Chạy notebook trong `notebooks/` theo thứ tự từ `00` đến `05`. Các notebook huấn luyện và so sánh model dùng Fit và Validation. Notebook `05_model_evaluation.ipynb` mặc định đặt `RUN_FINAL_TEST = False`; không có kết quả Final Test nào được báo cáo ở thời điểm hiện tại.

Hướng dẫn notebook chi tiết nằm trong `notebooks/README.md`.

## Quy trình Machine Learning

| Thành phần | Chức năng |
|---|---|
| `src/preprocessing.py` | Làm sạch URL/nhãn và trích xuất registered domain phục vụ chia nhóm |
| `src/feature_extraction.py` | Extractor dùng chung cho notebook và demo, tạo 24 đặc trưng từ URL |
| `src/modeling.py` | Định nghĩa pipeline Random Forest, Logistic Regression và KNN |
| `src/evaluation.py` | Tính metric cho lớp Phishing và áp dụng quy tắc chọn model |
| `src/train/export_partitions.py` | Chia Fit/Validation/Test theo registered domain và tạo manifest/hash |

### Notebooks và demo

| File | Nội dung |
|---|---|
| `00_eda.ipynb` | Exploratory Data Analysis |
| `01_feature_engineering.ipynb` | Trích xuất và phân tích đặc trưng |
| `02_random_forest.ipynb` | Huấn luyện và đánh giá Random Forest |
| `03_logistic_regression.ipynb` | Huấn luyện và đánh giá Logistic Regression |
| `04_knn.ipynb` | Huấn luyện và đánh giá KNN |
| `05_model_evaluation.ipynb` | So sánh model, phân tích Config A/B, chọn model và tạo demo bundle |
| `demo_app.py` | Streamlit demo, tại `notebooks/demo_app.py` |

### Cấu hình mô hình

- **Random Forest:** 250 cây, `max_features="sqrt"`, `class_weight="balanced_subsample"`.
- **Logistic Regression:** `StandardScaler`, `max_iter=1500`, `class_weight="balanced"`.
- **KNN:** `n_neighbors=5`, sử dụng `StandardScaler`.
- Các pipeline dùng `SimpleImputer(strategy="median")`.

Chọn model theo F1 của lớp Phishing trên Validation. Nếu F1 chênh không quá 0,001, dùng Recall để phân định; nếu vẫn hòa trong ngưỡng đó, ưu tiên thời gian dự đoán thấp hơn.

## Kết quả Validation hiện có

Bảng dưới đây là kết quả trên Validation gồm 9.342 URL: 6.732 Legitimate và 2.610 Phishing. Đây không phải kết quả Final Test.

| Model | Accuracy | Precision | Recall | F1 (Phishing) |
|---|---:|---:|---:|---:|
| **Random Forest (được chọn)** | **0.8793** | **0.7507** | 0.8502 | **0.7973** |
| KNN | 0.8404 | 0.6816 | 0.8046 | 0.7380 |
| Logistic Regression | 0.7640 | 0.5504 | **0.8479** | 0.6675 |

Random Forest hiện được chọn vì có F1 Validation cao nhất. Validation metrics mô tả hiệu suất trên partition này; chúng không đại diện cho hiệu suất production hoặc bảo đảm khả năng tổng quát hóa ngoài dữ liệu đã đánh giá.

### Thí nghiệm Config A/B

Config A dùng 24 đặc trưng; Config B là exploratory feature ablation, loại bỏ thông tin scheme và `www` để còn 22 đặc trưng. F1 dưới đây lấy từ output đã lưu trong cell so sánh của `05_model_evaluation.ipynb`; Config A khớp với các JSON Validation mới nhất.

| Model | Config A (24 features) | Config B (22 features) |
|---|---:|---:|
| Random Forest | 0.7973 | 0.7828 |
| Logistic Regression | 0.6675 | 0.6310 |
| KNN | 0.7380 | 0.6843 |

Lưu ý: file `reports/tables/validation_results_A_vs_B.csv` vẫn chứa số liệu từ split cũ và chưa khớp với output notebook hiện tại; không dùng CSV đó làm nguồn cho bảng này. Đây là so sánh exploratory trên Validation, không phải đánh giá độc lập hoặc bằng chứng về quan hệ nhân quả.

### Quan sát từ EDA

Các tỷ lệ dưới đây được tính trên Fit theo `reports/tables/eda_structure_bias.csv`:

| Đặc trưng | Legitimate | Phishing |
|---|---:|---:|
| `has_https` | 87,57% | 79,12% |
| `has_www` | 49,48% | 7,02% |
| `has_path` | 89,99% | 55,06% |
| `has_query` | 26,68% | 11,51% |
| `is_ip_hostname` | 0,00% | 2,21% |

Đây là các quan sát thống kê riêng của dataset hiện tại, không phải đặc điểm phổ quát của mọi URL Legitimate hoặc Phishing.

## Final Test và giới hạn

`RUN_FINAL_TEST = False` theo mặc định. Hiện chưa có kết quả Final Test được báo cáo; không tuyên bố model đã được đánh giá trên một Test set độc lập, chưa từng được xem. Validation metrics không phải bằng chứng về hiệu suất production.

- **Phạm vi đặc trưng:** Chỉ dùng 24 đặc trưng lexical/structural từ chuỗi URL; không dùng nội dung website hoặc tín hiệu ngữ cảnh.
- **Nguồn dữ liệu:** Dùng một nguồn dataset; SHA-256 local chưa được khớp độc lập với file gốc.
- **Đánh giá:** Chưa báo cáo Final Test; các metric hiện có là Validation metrics.
- **Triển khai:** Demo Streamlit phục vụ thử nghiệm, chưa được đánh giá trong môi trường production.
- **Ứng dụng thực tế:** Kết quả dự đoán chỉ mang tính tham khảo, không nên là căn cứ bảo mật duy nhất.

## Future Work

- Bổ sung nguồn dữ liệu Legitimate và Phishing để đánh giá tính đa dạng.
- Nghiên cứu thêm đặc trưng URL phù hợp trong phạm vi phân tích chuỗi URL.
- Thực hiện đánh giá độc lập sau khi chốt quy trình thực nghiệm.
- Tối ưu kích thước model bundle và nghiên cứu cách triển khai demo.

## Kiểm thử

Chạy test suite từ thư mục gốc:

```powershell
python -m pytest -q
```

## Cấu trúc repository

```text
.
├── data/
│   ├── demo/             # File CSV mẫu cho demo
│   ├── raw/              # Dataset gốc (Git ignored)
│   └── partitions/       # Fit/Validation/Test (Git ignored)
├── models/               # Model bundle (Git ignored)
├── notebooks/            # Notebook và Streamlit demo
├── reports/              # Bảng và biểu đồ
├── src/                  # Preprocessing, features, models, evaluation
├── tests/
├── requirements.txt
├── requirements-lock.txt
└── pytest.ini
```

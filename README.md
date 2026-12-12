# Phishing URL Detection

Dự án sử dụng Machine Learning để phân loại URL thành hai lớp:

- `Legitimate` (`0`): URL hợp lệ.
- `Phishing` (`1`): URL lừa đảo.

Mô hình sử dụng 24 đặc trưng lexical/structural được trích xuất trực tiếp từ chuỗi URL. Ứng dụng chỉ phân tích chuỗi URL đầu vào; không truy cập website đích, không gửi HTTP request và không thực hiện tra cứu DNS.

## Dataset và nhãn

Source hiện tại đọc dữ liệu từ:

```text
data/raw/dataset2.csv
```

File CSV cần có hai cột:

- `URL`: chuỗi URL đầu vào.
- `Label`: nhãn phân loại.

Quy ước nhãn:

| Label | Ý nghĩa |
|---|---|
| `0` | Legitimate |
| `1` | Phishing |

### Nguồn dữ liệu

Nguồn tham chiếu có thông tin tương ứng với bộ dữ liệu công khai:

- **Contributor:** Tandin Wangchuk
- **Dataset:** Phishing URL dataset
- **Repository:** Mendeley Data, Version 1
- **DOI:** [10.17632/3jddhy2f6s.1](https://doi.org/10.17632/3jddhy2f6s.1)
- **Giấy phép được công bố:** CC BY 4.0

File `dataset2.csv` đang sử dụng có cùng tổng số dòng và phân bố nhãn với metadata của bộ dữ liệu công khai. Tuy nhiên, SHA-256 của file local chưa được đối chiếu với file gốc. Vì vậy, nguồn gốc chính xác của file chưa được xác minh độc lập.

Trước khi công khai hoặc phân phối lại file CSV, cần kiểm tra file nguồn và các điều khoản sử dụng, phân phối dữ liệu áp dụng.

### Thống kê dữ liệu

Metadata của bộ dữ liệu ban đầu ghi nhận 149.726 URL:

| Nhãn | Số lượng |
|---|---:|
| Legitimate (`0`) | 94.919 |
| Phishing (`1`) | 54.807 |
| **Tổng** | **149.726** |

Sau preprocessing, còn lại 129.754 URL:

| Bước xử lý | Số lượng |
|---|---:|
| Dữ liệu thô | 149.726 |
| Loại các dòng URL trùng | 19.949 |
| Loại do các điều kiện làm sạch khác | 23 |
| **Sau làm sạch** | **129.754** |

Phân bố nhãn sau làm sạch:

| Nhãn | Số lượng | Tỷ lệ |
|---|---:|---:|
| Legitimate (`0`) | 74.970 | 57,78% |
| Phishing (`1`) | 54.784 | 42,22% |
| **Tổng** | **129.754** | **100%** |

Preprocessing loại bỏ URL không hợp lệ, nhãn ngoài `{0, 1}`, URL trùng và các trường hợp URL có nhãn mâu thuẫn.

### Chia dữ liệu

Dữ liệu được chia thành ba partition theo registered domain bằng `GroupShuffleSplit`:

| Partition | Số lượng URL |
|---|---:|
| Fit | 89.984 |
| Validation | 14.224 |
| Test | 25.546 |
| **Tổng** | **129.754** |

Cách chia theo registered domain nhằm hạn chế việc các URL thuộc cùng một domain xuất hiện ở nhiều partition.

Code tạo partition có kiểm tra trùng registered domain và báo lỗi nếu phát hiện overlap. Tuy nhiên, trường `domain_overlap = 0` trong manifest hiện được ghi cố định, chưa được tính lại độc lập từ các partition đã tạo.

File CSV raw và các partition được Git ignore, không đưa vào repository.

## Cài đặt và chạy demo

### Yêu cầu môi trường

- Python 3.14 (môi trường phát triển gốc: Python 3.14.7).
- Dependencies được khai báo trong `requirements.txt` và `requirements-lock.txt`.

Từ thư mục gốc của repository, cài đặt dependencies:

```powershell
python -m pip install -r requirements.txt
```

### Chạy Streamlit

```powershell
python -m streamlit run notebooks/demo_app.py
```

Demo cần model bundle tại:

```text
models/demo_bundle.joblib
```

Bundle không được đưa vào Git. Khi khởi động, ứng dụng kiểm tra:

- Thứ tự của 24 đặc trưng.
- SHA-256 của `src/feature_extraction.py`.
- Phiên bản scikit-learn.

Nếu các thông tin này không tương thích với bundle, ứng dụng sẽ từ chối sử dụng bundle đó. Khi source extractor hoặc môi trường scikit-learn thay đổi, cần tạo lại bundle và kiểm tra tương thích trước khi chạy demo.

### Chức năng demo

Ứng dụng hỗ trợ hai chế độ:

1. Nhập một URL để dự đoán.
2. Tải lên CSV để dự đoán hàng loạt.

CSV đầu vào cần có cột `url`, hỗ trợ tối đa 50.000 dòng và có thể có thêm cột `label` để đối chiếu kết quả.

File CSV mẫu:

```text
data/demo/demo_urls.csv
```

Ứng dụng chỉ thực hiện suy luận trên chuỗi URL, không truy cập website đích hoặc thực hiện các truy vấn mạng.

## Tái tạo quy trình huấn luyện

Để tái tạo quy trình thực nghiệm:

**Bước 1.** Đặt file `dataset2.csv` vào:

```text
data/raw/dataset2.csv
```

**Bước 2.** Tạo partitions và manifest:

```powershell
python -m src.train.export_partitions
```

Có thể thêm `--force` để tạo lại partitions:

```powershell
python -m src.train.export_partitions --force
```

**Bước 3.** Chạy các notebook trong thư mục `notebooks/` theo thứ tự từ `00` đến `05`.

Hướng dẫn chi tiết được trình bày trong:

```text
notebooks/README.md
```

Notebook `05_model_evaluation.ipynb` thực hiện so sánh mô hình, lựa chọn model và tạo:

```text
models/demo_bundle.joblib
```

**Lưu ý về Final Test:** Notebook hiện đặt `RUN_FINAL_TEST = False` và báo cáo hiện tại chưa có kết quả Final Test. Lịch sử truy cập Test trước đó chưa được xác minh độc lập. Chỉ thực hiện Final Test sau khi đã chốt quy trình và mô hình. Notebook có cơ chế kiểm tra hash của `test.csv` và từ chối chạy lại theo cấu hình hiện tại.

## Quy trình Machine Learning

| Thành phần | Chức năng |
|---|---|
| `src/preprocessing.py` | Làm sạch URL, nhãn và trích xuất registered domain phục vụ chia nhóm |
| `src/feature_extraction.py` | Extractor dùng chung cho notebook và demo, tạo 24 đặc trưng |
| `src/modeling.py` | Định nghĩa pipeline Random Forest, Logistic Regression và KNN |
| `src/evaluation.py` | Tính metric cho lớp Phishing và áp dụng quy tắc lựa chọn mô hình |
| `src/train/export_partitions.py` | Chia Fit/Validation/Test theo registered domain, tạo manifest và hash |

Các notebook:

| Notebook | Nội dung |
|---|---|
| `00_eda.ipynb` | Exploratory Data Analysis |
| `01_feature_engineering.ipynb` | Trích xuất và phân tích đặc trưng |
| `02_rf.ipynb` | Huấn luyện và đánh giá Random Forest |
| `03_lr.ipynb` | Huấn luyện và đánh giá Logistic Regression |
| `04_knn.ipynb` | Huấn luyện và đánh giá KNN |
| `05_model_evaluation.ipynb` | So sánh mô hình, thí nghiệm Config A/B, đánh giá và tạo demo bundle |

### Cấu hình mô hình

- **Random Forest:** 250 cây, `max_features=sqrt`, `class_weight=balanced_subsample`.
- **Logistic Regression:** `StandardScaler`, `max_iter=1500`, `class_weight=balanced`.
- **KNN:** 5 neighbors, sử dụng `StandardScaler`.

Các pipeline sử dụng `SimpleImputer` với chiến lược điền giá trị trung vị.

Quy tắc chọn mô hình dựa trên F1 của lớp Phishing. Nếu F1 chênh lệch không quá 0,001, sử dụng Recall để phân định; nếu vẫn cần phân định, ưu tiên thời gian dự đoán thấp hơn.

## Kết quả hiện có

Các bảng kết quả được lưu trong:

```text
reports/tables/
```

Bảng dưới đây là kết quả trên **Validation (14.224 URL)**. Đây không phải kết quả Final Test.

| Mô hình | Accuracy | Precision | Recall | F1 (Phishing) |
|---|---:|---:|---:|---:|
| **Logistic Regression (được chọn)** | **0,8430** | 0,7957 | **0,8532** | **0,8234** |
| KNN | 0,8149 | 0,7984 | 0,7606 | 0,7791 |
| Random Forest | 0,8008 | **0,8482** | 0,6526 | 0,7377 |

Logistic Regression được chọn vì có F1 cao nhất trên Validation, khoảng `0.82344`.

Các kết quả này chỉ phản ánh hiệu suất trên partition Validation. Chưa có kết quả Final Test được báo cáo nên chưa thể khẳng định khả năng tổng quát hóa trên dữ liệu độc lập hoặc dữ liệu thực tế.

### Thí nghiệm Config A/B

Thí nghiệm Config B loại bỏ thông tin scheme và `www`, đồng thời giảm số đặc trưng từ 24 xuống 22.

| Mô hình | Config A (24 features) | Config B (22 features) |
|---|---:|---:|
| Logistic Regression | 0,8234 | 0,8036 |
| KNN | 0,7791 | 0,7755 |
| Random Forest | 0,7377 | 0,7052 |

Các giá trị là F1 trên Validation. Đây là thí nghiệm so sánh cấu hình đặc trưng, không phải bằng chứng về quan hệ nhân quả hoặc khả năng tổng quát hóa trên dữ liệu độc lập.

### Quan sát từ EDA

Kết quả trong `reports/tables/eda_structure_bias.csv` cho thấy sự khác biệt về cấu trúc URL giữa hai nhãn trong tập Fit.

Một số tỷ lệ quan sát được:

| Đặc trưng | Legitimate | Phishing |
|---|---:|---:|
| Có `www` | 48,62% | 2,98% |
| Có path | 89,20% | 39,62% |
| Có query | 27,42% | 5,51% |

Trong dataset này, URL Phishing có tỷ lệ xuất hiện `www`, path và query thấp hơn URL Legitimate.

Đây là các mẫu thống kê quan sát được trong bộ dữ liệu đang sử dụng, không phải đặc điểm phổ quát của mọi URL Phishing. Mô hình có thể học các đặc điểm gắn với cách thu thập và phân bố dữ liệu.

## Hạn chế

- **Phạm vi đặc trưng:** Chỉ phân tích chuỗi URL với 24 đặc trưng lexical/structural; chưa sử dụng N-gram, nội dung website hoặc các tín hiệu ngữ cảnh khác.
- **Nguồn dữ liệu:** Hiện sử dụng một nguồn dữ liệu; chưa đối chiếu SHA-256 của file local với file gốc và có thể tồn tại thiên lệch trong phân bố URL.
- **Đánh giá:** Chưa có kết quả Final Test được báo cáo; chưa thực hiện tinh chỉnh siêu tham số và chưa báo cáo ROC-AUC, PR-AUC.
- **Triển khai:** Demo Streamlit phục vụ thử nghiệm, chưa được đánh giá trong môi trường production.
- **Ứng dụng thực tế:** Kết quả dự đoán chỉ mang tính tham khảo, không nên được sử dụng làm căn cứ bảo mật duy nhất.

## Future Work

- Bổ sung nhiều nguồn dữ liệu Legitimate và Phishing để đánh giá tính đa dạng.
- Nghiên cứu thêm đặc trưng URL, N-gram và các tín hiệu ngữ cảnh phù hợp.
- Thực hiện đánh giá độc lập sau khi hoàn thiện quy trình thực nghiệm.
- Tinh chỉnh siêu tham số bằng phương pháp tìm kiếm phù hợp.
- Tối ưu kích thước model bundle và nghiên cứu triển khai API, giám sát mô hình.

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
│   └── partitions/       # Các partition được tạo (Git ignored)
│
├── models/               # Model bundle (Git ignored)
│
├── notebooks/            # EDA, huấn luyện, đánh giá và Streamlit demo
│
├── reports/              # Báo cáo, bảng và biểu đồ
│
├── src/                  # Preprocessing, features, models, evaluation
│
├── tests/
├── requirements.txt
├── requirements-lock.txt
└── pytest.ini
```


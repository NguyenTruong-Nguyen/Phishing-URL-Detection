# Notebooks

Chạy theo thứ tự (kernel `.venv`, thư mục làm việc tự nhận từ vị trí notebook):

| File | Việc |
|---|---|
| 00_eda | Khám phá Fit; thiên lệch https/www/path; đối chiếu dữ liệu gốc |
| 01_feature_engineering | 24 feature, tương quan, minh họa cấu hình B |
| 02_random_forest | RF trên Validation (không có Test) |
| 03_logistic_regression | LR trên Validation (không có Test) |
| 04_knn | KNN trên Validation (không có Test) |
| 05_model_evaluation | Huấn luyện chính thức, chọn model, A vs B, tạo bundle, Final Test |

**Final Test** (cell cuối của 05): chỉ đặt `RUN_FINAL_TEST = True` và `SELECTED_MODEL` sau khi đã chốt model ở mục 2.
Cell kiểm tra hash `test.csv` và từ chối chạy lần hai.

`demo_app.py` chỉ đọc `models/demo_bundle.joblib`; không huấn luyện. Nếu hash `feature_extraction.py` đổi, app báo bundle lỗi thời và bạn phải chạy lại notebook 05.

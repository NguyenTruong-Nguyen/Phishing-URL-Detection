# Thay đổi để chạy với dataset2.csv (2026-12-09)

1. src/preprocessing.py: cột `URL`,`Label` (không phân biệt hoa/thường); nhãn giữ nguyên (0 = hợp lệ, 1 = phishing), không đảo như PhiUSIIL.
2. src/train/_common.py: RAW_PATH -> data/raw/dataset2.csv.
3. tests/helpers.py, test_preprocessing.py, test_demo_app.py: dữ liệu giả theo định dạng dataset2; thêm test đọc file dataset2.
4. notebooks/00_eda.ipynb: sửa câu mô tả PhiUSIIL.
5. Đã xóa kết quả cũ của PhiUSIIL, tạo lại partitions (data/partitions), reports/tables, reports/figures, models/demo_bundle.joblib.
6. Final Test CHƯA chạy (RUN_FINAL_TEST=False trong notebook 05).

Chạy lại từ đầu (PowerShell, trong thư mục Phishing-URL-Detection):
  pip install -r requirements.txt
  python -m pytest -q --basetemp=.pytest_tmp
  # partitions đã có; không cần export lại. Muốn export lại: xóa data/partitions rồi python -m src.train.export_partitions
  # chạy notebook 00 -> 05 theo thứ tự
  streamlit run notebooks/demo_app.py

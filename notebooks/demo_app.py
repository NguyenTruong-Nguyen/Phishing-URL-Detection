"""Demo Streamlit: chỉ đọc models/demo_bundle.joblib (tạo từ notebook 05), không huấn luyện.

Chạy từ Git root:  python -m streamlit run notebooks/demo_app.py
"""
import ipaddress
import sys
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.evaluation import evaluate_classifier
from src.feature_extraction import FEATURE_COLUMNS, extract_features_df, has_scheme
from src.preprocessing import inspect_url
from src.train._common import sha256_file

BUNDLE_PATH = PROJECT_ROOT / "models" / "demo_bundle.joblib"
EXTRACTOR_PATH = PROJECT_ROOT / "src" / "feature_extraction.py"
ALL_MODELS = "So sánh cả 3 model"
MAX_CSV_ROWS = 50_000
REQUIRED_KEYS = ["models", "feature_columns", "label_mapping", "selected_model", "check_urls",
                 "check_features", "check_proba", "fit_sha256", "validation_sha256",
                 "feature_extraction_sha256", "validation_results", "sklearn_version"]


def load_bundle(path: Path = BUNDLE_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"Chưa có bundle: {path}. Hãy chạy notebook 05 trước.")
    return joblib.load(path)


def validate_bundle(bundle: dict) -> list[str]:
    """Trả về danh sách vấn đề (rỗng = hợp lệ)."""
    problems = [f"thiếu trường '{k}'" for k in REQUIRED_KEYS if k not in bundle]
    bundle_sklearn = bundle.get("sklearn_version")
    if bundle_sklearn is None:
        problems.append(
            f"thiếu sklearn_version trong bundle; phiên bản hiện tại là {sklearn.__version__}, "
            "không thể xác nhận tương thích."
        )
    elif bundle_sklearn != sklearn.__version__:
        problems.append(
            f"sklearn version không khớp: bundle={bundle_sklearn}, "
            f"hiện tại={sklearn.__version__}; cần cùng phiên bản để bảo đảm tương thích."
        )
    if problems:
        return problems
    if list(bundle["feature_columns"]) != FEATURE_COLUMNS:
        problems.append("feature_columns không khớp extractor hiện tại")
    if bundle["feature_extraction_sha256"] != sha256_file(EXTRACTOR_PATH):
        problems.append("hash feature_extraction.py khác lúc huấn luyện; hãy huấn luyện lại ở notebook 05")
    for name, model in bundle["models"].items():
        classes = getattr(model, "classes_", None)
        if classes is None or list(classes) != [0, 1]:
            problems.append(f"model {name} có classes_ không hợp lệ; yêu cầu đúng [0, 1].")
    if not problems:
        feats = extract_features_df(bundle["check_urls"])
        for name, model in bundle["models"].items():
            if not np.allclose(model.predict_proba(feats)[:, 1], bundle["check_proba"][name], atol=1e-6):
                problems.append(f"xác suất mẫu của {name} không khớp")
    return problems


def validate_demo_url(url) -> tuple[bool, str]:
    """Kiểm tra URL theo parser và quy tắc hostname của demo, không sửa chuỗi đầu vào."""
    valid, reason = inspect_url(url)
    if not valid:
        return False, reason
    if any(unicodedata.category(ch) == "Cc" for ch in url):
        return False, "URL chứa ký tự điều khiển."

    candidate = url.strip()
    try:
        parts = urlsplit(candidate if has_scheme(candidate) else "//" + candidate)
        hostname = parts.hostname
        _ = parts.port  # Truy cập thuộc tính để parser từ chối port sai định dạng/phạm vi.
    except ValueError:
        return False, "Hostname, địa chỉ IP hoặc cổng trong URL không hợp lệ."
    if not hostname:
        return False, "URL không có hostname."

    try:
        ipaddress.ip_address(hostname.strip("[]"))
        return True, "ok"
    except ValueError:
        pass

    domain = hostname[:-1] if hostname.endswith(".") else hostname
    labels = domain.split(".")
    if len(labels) < 2 or any(not label for label in labels):
        return False, "Hostname phải có ít nhất hai nhãn không rỗng."
    if all(unicodedata.category(ch) == "Nd" for ch in labels[-1]):
        return False, "Nhãn cuối của hostname không được chỉ gồm chữ số."
    for label in labels:
        if any(not (unicodedata.category(ch).startswith(("L", "M"))
                    or unicodedata.category(ch) == "Nd" or ch in "-_") for ch in label):
            return False, "Hostname chứa ký tự không được hỗ trợ."
    return True, "ok"


def read_uploaded_csv(uploaded_file) -> tuple[pd.DataFrame | None, str | None]:
    """Đọc CSV tải lên và trả thông báo thân thiện khi nội dung không dùng được."""
    try:
        df = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        return None, "Tệp CSV rỗng hoặc thiếu dòng tiêu đề."
    except pd.errors.ParserError:
        return None, "Tệp không đúng định dạng CSV. Hãy kiểm tra dấu phân cách và các dòng dữ liệu."
    except UnicodeDecodeError:
        return None, "Không đọc được bảng mã của tệp. Hãy lưu CSV bằng UTF-8 rồi tải lại."

    if not isinstance(df.index, pd.RangeIndex):
        return None, "Có dòng thừa cột; URL chứa dấu phẩy phải đặt trong ngoặc kép."
    if "url" not in df.columns:
        return None, "CSV thiếu cột bắt buộc 'url'; chưa có dự đoán nào được thực hiện."
    if df.empty:
        return None, "CSV có tiêu đề nhưng không có dòng dữ liệu."
    return df, None


def process_uploaded_csv(bundle: dict, uploaded_file, model_names):
    """Đọc CSV, từ chối lỗi trước khi dự đoán, rồi trả dữ liệu và kết quả dự đoán."""
    df, error = read_uploaded_csv(uploaded_file)
    if error:
        return None, None, error
    if len(df) > MAX_CSV_ROWS:
        return None, None, f"CSV vượt giới hạn {MAX_CSV_ROWS:,} dòng."
    return df, predict_urls(bundle, df["url"].tolist(), model_names), None


def predict_urls(bundle: dict, urls, model_names=None) -> pd.DataFrame:
    """Dự đoán cho nhiều URL. URL không hợp lệ bị từ chối (cột valid=False, kèm reason)."""
    model_names = list(model_names or bundle["models"])
    names = bundle["label_mapping"]
    urls = [u if isinstance(u, str) else "" for u in urls]
    checks = [validate_demo_url(u) for u in urls]
    out = pd.DataFrame({"url": urls, "valid": [c[0] for c in checks], "reason": [c[1] for c in checks]})
    ok = out["valid"].values
    for name in model_names:
        out[f"{name} | nhãn"] = pd.Series([None] * len(out), dtype="object")
        out[f"{name} | P(phishing)"] = np.nan
        if ok.any():
            feats = extract_features_df(out.loc[ok, "url"])
            model = bundle["models"][name]
            pred = model.predict(feats)
            out.loc[ok, f"{name} | P(phishing)"] = model.predict_proba(feats)[:, 1]
            out.loc[ok, f"{name} | nhãn"] = [names[int(p)] for p in pred]
    return out


def evaluate_labeled(bundle: dict, df: pd.DataFrame, model_names) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """df có cột url, label (0/1). Trả về (bảng metric, kết quả dự đoán, số dòng bị từ chối)."""
    pred = predict_urls(bundle, df["url"].tolist(), model_names)
    label = pd.to_numeric(df["label"], errors="coerce").values
    keep = pred["valid"].values & np.isin(label, [0, 1])
    pred["label_thật"] = label
    skipped = int((~keep).sum())
    if not keep.any():
        return pd.DataFrame(), pred, skipped
    rows = {}
    inv = {v: k for k, v in bundle["label_mapping"].items()}
    for name in model_names:
        y_pred = pred.loc[keep, f"{name} | nhãn"].map(inv).astype(int)
        m = evaluate_classifier(label[keep].astype(int), y_pred.values)
        rows[name] = {k: m[k] for k in ("accuracy", "precision", "recall", "f1", "fp", "fn", "tn", "tp")}
    return pd.DataFrame(rows).T, pred, skipped


def main():
    import matplotlib.pyplot as plt
    import streamlit as st

    st.set_page_config(page_title="Phát hiện URL lừa đảo", page_icon="🛡️", layout="wide")
    st.title("🛡️ Phát hiện URL lừa đảo")
    st.caption("Chỉ phân tích chuỗi URL, không truy cập website đích. Kết quả chỉ mang tính tham khảo.")

    @st.cache_resource
    def _load():
        b = load_bundle()
        return b, validate_bundle(b)

    try:
        bundle, problems = _load()
    except FileNotFoundError as e:
        st.error(str(e)); st.stop()
    if problems:
        st.error("Bundle không hợp lệ:\n- " + "\n- ".join(problems)); st.stop()

    models = list(bundle["models"])
    with st.sidebar:
        choice = st.radio("Chọn model", models + [ALL_MODELS], index=models.index(bundle["selected_model"]))
        st.info(f"Model được chọn trên Validation: **{bundle['selected_model']}**")
        with st.expander("Kết quả Validation"):
            st.dataframe(pd.DataFrame(bundle["validation_results"]).T[["f1", "recall", "precision", "fp", "fn"]].round(5))
        st.caption(f"commit: {str(bundle['source_commit'])[:8]} | sklearn {bundle['sklearn_version']}")
    active = models if choice == ALL_MODELS else [choice]

    tab1, tab2 = st.tabs(["Một URL", "Tải CSV"])
    with tab1:
        url = st.text_input("Nhập URL", placeholder="https://example.com/path?x=1")
        if st.button("Dự đoán", type="primary") and url:
            res = predict_urls(bundle, [url], active).iloc[0]
            if not res["valid"]:
                st.warning(f"Đầu vào không hợp lệ: {res['reason']}")
            else:
                cols = st.columns(len(active))
                for col, name in zip(cols, active):
                    label, p = res[f"{name} | nhãn"], res[f"{name} | P(phishing)"]
                    (col.error if label == "Phishing" else col.success)(f"**{name}**: {label}")
                    col.metric("P(phishing)", f"{p:.1%}")
                with st.expander("24 feature"):
                    st.dataframe(extract_features_df([url]).T.rename(columns={0: "giá trị"}))

    with tab2:
        up = st.file_uploader("CSV có cột `url` (tùy chọn: cột `label` 0/1)", type="csv")
        if up is not None:
            df, result, read_error = process_uploaded_csv(bundle, up, active)
            if read_error:
                st.error(read_error)
            else:
                n_bad = int((~result["valid"]).sum())
                if n_bad:
                    st.warning(f"{n_bad} dòng không hợp lệ bị từ chối (xem cột reason). "
                               "Hạn chế: URL thiếu scheme nhưng có '://' trong query bị từ chối.")
                if "label" in df.columns:
                    table, result, skipped = evaluate_labeled(bundle, df, active)
                    st.subheader("Chỉ số trên file có nhãn")
                    if table.empty:
                        st.info(f"Không có dòng nào vừa có URL hợp lệ vừa có nhãn 0/1; không thể tính metric. Đã bỏ qua {skipped} dòng.")
                    else:
                        st.caption(f"Bỏ qua {skipped} dòng (không hợp lệ hoặc nhãn không phải 0/1). "
                                   "Tập demo chỉ để minh họa, không dùng để chọn model.")
                        st.dataframe(table.round(4))
                        inv = {v: k for k, v in bundle["label_mapping"].items()}
                        ok = result["valid"] & result["label_thật"].isin([0, 1])
                        fig, axes = plt.subplots(1, len(active), figsize=(4.5 * len(active), 3.5), squeeze=False)
                        for ax, name in zip(axes[0], active):
                            yp = result.loc[ok, f"{name} | nhãn"].map(inv).astype(int)
                            m = evaluate_classifier(result.loc[ok, "label_thật"].astype(int), yp)
                            ax.imshow([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], cmap="Blues")
                            for (i, j), v in np.ndenumerate([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]):
                                ax.text(j, i, v, ha="center", va="center")
                            ax.set_xticks([0, 1], ["Legit", "Phish"]); ax.set_yticks([0, 1], ["Legit", "Phish"])
                            ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thật"); ax.set_title(name)
                        st.pyplot(fig)
                st.dataframe(result)
                st.download_button("Tải kết quả CSV", result.to_csv(index=False).encode("utf-8-sig"),
                                   "ket_qua_du_doan.csv", "text/csv")


if __name__ == "__main__":
    main()

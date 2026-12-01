import io
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.io import imread
from skimage.transform import resize
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC

# --- Page Config ---
st.set_page_config(
    page_title="ParkSense · Parking Spot Classifier",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Base Configuration (Preserved from py.py) ---
DEFAULT_INPUT_DIR = "C:/Users/Administrator/Documents/Image Classifier/images"
CATEGORIES = ["empty", "not_empty"]
MODEL_CACHE_FILE = "parking_svc_model.joblib"
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# --- Modern UI & Custom File-Attach CSS ---
st.markdown(
    """
    <style>
    /* Global layout polish */
    [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at top right, #111c33 0%, #0b1120 45%, #090d16 100%);
        color: #f8fafc;
    }
    [data-testid="stSidebar"] {
        background-color: #0d1424;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    [data-testid="stHeader"] {
        background: transparent;
    }

    /* Hero header */
    .hero-wrap {
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.72), rgba(15, 23, 42, 0.88));
        border: 1px solid rgba(148, 163, 184, 0.16);
        margin-bottom: 1.4rem;
    }
    .hero-tag {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #60a5fa;
        background: rgba(59, 130, 246, 0.12);
        border: 1px solid rgba(59, 130, 246, 0.28);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0;
        color: #f8fafc;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0.35rem 0 0 0;
    }

    /* Modern File Uploader & Attach Button */
    [data-testid="stFileUploader"] {
        margin-top: 0.4rem;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.55), rgba(15, 23, 42, 0.75));
        border: 2px dashed rgba(96, 165, 250, 0.45);
        border-radius: 18px;
        padding: 2rem 1.5rem;
        transition: all 0.22s ease;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #3b82f6;
        background: linear-gradient(180deg, rgba(37, 99, 235, 0.12), rgba(15, 23, 42, 0.85));
        transform: translateY(-2px);
        box-shadow: 0 14px 34px rgba(37, 99, 235, 0.18);
    }
    [data-testid="stFileUploaderDropzone"] button {
        background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 0.55rem 1.35rem !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        letter-spacing: 0.01em;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.38);
        transition: all 0.18s ease !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        background: linear-gradient(135deg, #3b82f6, #2563eb) !important;
        transform: translateY(-1px);
        box-shadow: 0 6px 18px rgba(59, 130, 246, 0.5);
    }

    /* Metric & Prediction Cards */
    .stat-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 1rem 1.2rem;
    }
    .stat-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
    }
    .stat-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 0.2rem;
    }

    .result-card {
        background: rgba(15, 23, 42, 0.84);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }
    .badge-empty {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        color: #34d399;
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(52, 211, 153, 0.35);
    }
    .badge-occupied {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        color: #fb7185;
        background: rgba(244, 63, 94, 0.14);
        border: 1px solid rgba(251, 113, 133, 0.35);
    }
    .conf-track {
        width: 100%;
        height: 8px;
        background: rgba(148, 163, 184, 0.16);
        border-radius: 999px;
        overflow: hidden;
        margin-top: 0.45rem;
    }
    .conf-fill-empty {
        height: 100%;
        background: linear-gradient(90deg, #10b981, #34d399);
        border-radius: 999px;
    }
    .conf-fill-occupied {
        height: 100%;
        background: linear-gradient(90deg, #e11d48, #fb7185);
        border-radius: 999px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Base Model Pipeline (Minimal Changes from py.py) ---
def train_parking_model(input_dir: str):
    data = []
    labels = []

    for category_idx, category in enumerate(CATEGORIES):
        category_path = os.path.join(input_dir, category)
        if not os.path.isdir(category_path):
            raise FileNotFoundError(f"Missing category folder: {category_path}")

        for file in os.listdir(category_path):
            if not file.lower().endswith(VALID_EXTS):
                continue
            file_path = os.path.join(category_path, file)
            img = imread(file_path)
            if img.ndim == 3 and img.shape[2] == 4:
                img = img[:, :, :3]
            imgr = resize(img, (15, 15))
            data.append(imgr.flatten())
            labels.append(category_idx)

    data = np.asarray(data)
    labels = np.asarray(labels)

    data_tr, data_te, label_tr, label_te = train_test_split(
        data, labels, test_size=0.3, stratify=labels, random_state=42
    )

    classifier = SVC()
    parameters = [{"gamma": [0.01, 0.001, 0.0001], "C": [1, 10, 100, 1000]}]
    gridsearch = GridSearchCV(classifier, parameters)
    gridsearch.fit(data_tr, label_tr)

    best_model = gridsearch.best_estimator_
    test_acc = accuracy_score(label_te, best_model.predict(data_te))

    bundle = {
        "model": best_model,
        "accuracy": float(test_acc),
        "best_params": gridsearch.best_params_,
        "n_samples": int(len(data)),
    }
    joblib.dump(bundle, MODEL_CACHE_FILE)
    return bundle


@st.cache_resource(show_spinner="Training SVC model with GridSearchCV...")
def load_or_train_model(input_dir: str, cache_version: int = 0):
    if os.path.exists(MODEL_CACHE_FILE) and cache_version == 0:
        return joblib.load(MODEL_CACHE_FILE)
    return train_parking_model(input_dir)


def preprocess_uploaded_image(file_bytes: bytes, expected_features: int):
    try:
        img = imread(io.BytesIO(file_bytes))
    except Exception:
        img = np.array(Image.open(io.BytesIO(file_bytes)))

    # Match channel count to the trained model (e.g., strip PNG alpha channel)
    if expected_features == 15 * 15 * 3:
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
    elif expected_features == 15 * 15 and img.ndim == 3:
        img = img[:, :, :3].mean(axis=2)

    imgr = resize(img, (15, 15))
    return imgr.flatten().reshape(1, -1), imgr


def predict_spot(best_model, features: np.ndarray):
    pred_idx = int(best_model.predict(features)[0])
    margin = float(best_model.decision_function(features)[0])
    # Sigmoid on |margin| gives a smooth relative confidence indicator without slowing GridSearchCV
    margin_conf = float(1.0 / (1.0 + np.exp(-abs(margin))))
    return pred_idx, margin_conf, margin


# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("### Model Control")
    dataset_dir = st.text_input("Training Images Directory", value=DEFAULT_INPUT_DIR)
    show_model_view = st.toggle("Show 15×15 model input preview", value=False)

    if "retrain_count" not in st.session_state:
        st.session_state.retrain_count = 0

    retrain_clicked = st.button("Retrain Model from Folder", width="stretch")
    if retrain_clicked:
        if os.path.exists(MODEL_CACHE_FILE):
            os.remove(MODEL_CACHE_FILE)
        st.session_state.retrain_count += 1

    st.divider()
    try:
        bundle = load_or_train_model(dataset_dir, st.session_state.retrain_count)
        best_model = bundle["model"]
        st.success("Model Ready")
        st.metric("Test Accuracy", f"{bundle['accuracy'] * 100:.2f}%")
        st.caption(
            f"**Best Params:** C={bundle['best_params']['C']}, "
            f"gamma={bundle['best_params']['gamma']}  \n"
            f"**Dataset Size:** {bundle['n_samples']} images  \n"
            f"**Input Shape:** 15×15 flattened ({best_model.n_features_in_} features)"
        )
    except Exception as e:
        best_model = None
        st.error(f"Could not load or train model:\n\n{e}")

# --- Main Interface ---
st.markdown(
    """
    <div class="hero-wrap">
        <span class="hero-tag">Scikit-Learn · RBF-SVC Classifier</span>
        <h1 class="hero-title">Parking Lot Occupancy Classifier</h1>
        <p class="hero-sub">
            Attach one or more parking spot images from your laptop to classify them as
            <strong>Empty</strong> or <strong>Occupied</strong> in real time.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_files = st.file_uploader(
    "Attach parking lot image(s) from your computer",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    accept_multiple_files=True,
    help="Supports single images or batch uploads directly from your laptop.",
)

if best_model is None:
    st.warning("Point the sidebar directory to your `images/` folder containing `empty` and `not_empty` subfolders, then click **Retrain Model from Folder**.")
elif not uploaded_files:
    st.info("Drop or attach a parking spot photo above to run classification.")
else:
    results = []

    for uf in uploaded_files:
        raw_bytes = uf.getvalue()
        features, imgr = preprocess_uploaded_image(raw_bytes, best_model.n_features_in_)
        pred_idx, conf, margin = predict_spot(best_model, features)
        is_empty = pred_idx == 0
        results.append(
            {
                "file": uf.name,
                "raw_bytes": raw_bytes,
                "imgr": imgr,
                "is_empty": is_empty,
                "status": "Empty" if is_empty else "Occupied (Not Empty)",
                "confidence": conf,
                "margin": margin,
            }
        )

    # --- Top Summary Strip ---
    total_spots = len(results)
    empty_spots = sum(1 for r in results if r["is_empty"])
    occupied_spots = total_spots - empty_spots
    occupancy_rate = (occupied_spots / total_spots) * 100

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Images Checked</div>'
            f'<div class="stat-value">{total_spots}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Empty Spots</div>'
            f'<div class="stat-value" style="color:#34d399;">{empty_spots}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Occupied Spots</div>'
            f'<div class="stat-value" style="color:#fb7185;">{occupied_spots}</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Occupancy Rate</div>'
            f'<div class="stat-value">{occupancy_rate:.0f}%</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # --- Prediction Cards Grid ---
    cols_per_row = 2 if total_spots > 1 else 1
    for i in range(0, total_spots, cols_per_row):
        row_cols = st.columns(cols_per_row, gap="medium")
        for col, item in zip(row_cols, results[i : i + cols_per_row]):
            with col:
                with st.container(border=True):
                    img_col, info_col = st.columns([1.15, 1.35], gap="medium")
                    with img_col:
                        st.image(item["raw_bytes"], width="stretch")
                        if show_model_view:
                            st.image(
                                item["imgr"],
                                caption="15×15 Model Input",
                                width=120,
                                clamp=True,
                            )
                    with info_col:
                        badge_cls = "badge-empty" if item["is_empty"] else "badge-occupied"
                        bar_cls = "conf-fill-empty" if item["is_empty"] else "conf-fill-occupied"
                        conf_pct = item["confidence"] * 100

                        st.markdown(
                            f"""
                            <div style="padding-top: 0.25rem;">
                                <div style="color:#94a3b8; font-size:0.82rem; margin-bottom:0.45rem; word-break:break-all;">
                                    {item['file']}
                                </div>
                                <span class="{badge_cls}">{item['status']}</span>
                                <div style="margin-top: 1.1rem; display:flex; justify-content:space-between; font-size:0.85rem;">
                                    <span style="color:#94a3b8;">Margin Confidence</span>
                                    <span style="font-weight:600; color:#f8fafc;">{conf_pct:.1f}%</span>
                                </div>
                                <div class="conf-track">
                                    <div class="{bar_cls}" style="width:{conf_pct:.1f}%;"></div>
                                </div>
                                <div style="margin-top: 0.85rem; color:#64748b; font-size:0.78rem;">
                                    SVM decision score: <code>{item['margin']:+.3f}</code>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    # --- Batch Summary Table ---
    if total_spots > 1:
        st.markdown("#### Classification Summary")
        summary_df = pd.DataFrame(
            [
                {
                    "File Name": r["file"],
                    "Prediction": r["status"],
                    "Margin Confidence": f"{r['confidence'] * 100:.1f}%",
                    "Decision Score": round(r["margin"], 3),
                }
                for r in results
            ]
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)
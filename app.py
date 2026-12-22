
import streamlit as st
import pandas as pd
import numpy as np
import cv2
import joblib
import os
import tempfile
import hashlib
from datetime import datetime

from skimage.feature import graycomatrix, graycoprops

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Fruit Quality Detection",
    page_icon="🍎",
    layout="wide"
)

# ----------------------------------
# LOAD TRAINED MODEL
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
HISTORY_FILE = os.path.join(OUTPUT_DIR, "prediction_history.csv")

model = joblib.load(
    os.path.join(OUTPUT_DIR, "fruit_quality_model.pkl")
)

feature_columns = joblib.load(
    os.path.join(OUTPUT_DIR, "feature_columns.pkl")
)

# ----------------------------------
# SESSION STATE
# ----------------------------------

if "history" not in st.session_state:
    if os.path.exists(HISTORY_FILE):
        st.session_state.history = pd.read_csv(
            HISTORY_FILE
        ).to_dict("records")
    else:
        st.session_state.history = []

if "last_processed_hash" not in st.session_state:
    st.session_state.last_processed_hash = None

# ----------------------------------
# CUSTOM CSS
# ----------------------------------

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

h1 {
    color: #17365D;
}

.result-card {
    padding: 25px;
    border-radius: 15px;
    background-color: white;
    border: 1px solid #dddddd;
    text-align: center;
}

.success-text {
    color: #16803c;
    font-size: 30px;
    font-weight: bold;
}

.danger-text {
    color: #d62828;
    font-size: 30px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------------
# FEATURE EXTRACTION
# ----------------------------------

def extract_features(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read uploaded image.")

    image = cv2.resize(image, (128, 128))

    # IMAGE SEGMENTATION

    mask = np.zeros(image.shape[:2], np.uint8)

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    rect = (2, 2, 124, 124)

    cv2.grabCut(
        image,
        mask,
        rect,
        bg_model,
        fg_model,
        5,
        cv2.GC_INIT_WITH_RECT
    )

    foreground = np.where(
        (mask == 2) | (mask == 0), 0, 1
    ).astype("uint8")

    segmented = image * foreground[:, :, np.newaxis]

    # SHAPE FEATURES

    contours, _ = cv2.findContours(
        foreground,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError("Fruit could not be segmented.")

    largest_contour = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(largest_contour)

    perimeter = cv2.arcLength(
        largest_contour, True
    )

    circularity = (
        4 * np.pi * area / (perimeter ** 2)
        if perimeter > 0 else 0
    )

    # COLOUR FEATURES

    rgb = cv2.cvtColor(
        segmented, cv2.COLOR_BGR2RGB
    )

    hsv = cv2.cvtColor(
        segmented, cv2.COLOR_BGR2HSV
    )

    pixels = foreground == 1

    mean_red = np.mean(rgb[:, :, 0][pixels])
    mean_green = np.mean(rgb[:, :, 1][pixels])
    mean_blue = np.mean(rgb[:, :, 2][pixels])

    mean_hue = np.mean(hsv[:, :, 0][pixels])
    mean_saturation = np.mean(hsv[:, :, 1][pixels])
    mean_brightness = np.mean(hsv[:, :, 2][pixels])

    # TEXTURE FEATURES

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    x, y, w, h = cv2.boundingRect(
        largest_contour
    )

    gray_crop = gray[y:y+h, x:x+w]

    quantized = (
        gray_crop // 32
    ).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1],
        angles=[0],
        levels=8,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(
        glcm, "contrast"
    )[0, 0]

    homogeneity = graycoprops(
        glcm, "homogeneity"
    )[0, 0]

    energy = graycoprops(
        glcm, "energy"
    )[0, 0]

    correlation = graycoprops(
        glcm, "correlation"
    )[0, 0]

    return {
        "Area": area,
        "Perimeter": perimeter,
        "Circularity": circularity,
        "Mean_Red": mean_red,
        "Mean_Green": mean_green,
        "Mean_Blue": mean_blue,
        "Mean_Hue": mean_hue,
        "Mean_Saturation": mean_saturation,
        "Mean_Brightness": mean_brightness,
        "Contrast": contrast,
        "Homogeneity": homogeneity,
        "Energy": energy,
        "Correlation": correlation
    }

# ----------------------------------
# SIDEBAR
# ----------------------------------

st.sidebar.title("🍎 Fruit Quality System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Fruit Prediction",
        "Analytics Dashboard",
        "Prediction History",
        "Model Evaluation",
        "Image Processing Lab",
        "Dataset Analysis",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.subheader("Model Information")

st.sidebar.write("Algorithm: Random Forest")
st.sidebar.write("Features: 13")
st.sidebar.write("Fruit categories: 6")
st.sidebar.write("Test accuracy: 95.91%")

# ----------------------------------
# MAIN TITLE
# ----------------------------------

st.title("🍎 Fruit Quality Detection System")

st.write(
    "An intelligent fruit quality classification "
    "system using Digital Image Processing "
    "and Machine Learning."
)

st.markdown("---")

# ==================================
# PAGE 1: FRUIT PREDICTION
# ==================================

if page == "Fruit Prediction":

    st.header("Upload and Analyse Fruit")

    uploaded_file = st.file_uploader(
        "Choose an apple, banana or orange image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Uploaded Fruit")

            st.image(
                image_bytes,
                caption=uploaded_file.name,
                use_container_width=True
            )

        with col2:

            st.subheader("Prediction Result")

            temp_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".jpg"
                ) as temp_file:

                    temp_file.write(image_bytes)
                    temp_path = temp_file.name

                features = extract_features(temp_path)

                input_data = pd.DataFrame(
                    [features]
                )

                input_data = input_data[feature_columns]

                prediction = model.predict(
                    input_data
                )[0]

                probabilities = model.predict_proba(
                    input_data
                )[0]

                confidence = np.max(
                    probabilities
                ) * 100

                fruit_name = (
                    prediction.replace("fresh", "")
                    .replace("rotten", "")
                    .capitalize()
                )

                quality = (
                    "FRESH"
                    if prediction.startswith("fresh")
                    else "ROTTEN"
                )

                st.metric(
                    "Predicted Fruit",
                    fruit_name
                )

                if quality == "FRESH":

                    st.markdown(
                        '<div class="result-card">'
                        '<div class="success-text">'
                        '✓ FRESH'
                        '</div></div>',
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        '<div class="result-card">'
                        '<div class="danger-text">'
                        '✗ ROTTEN'
                        '</div></div>',
                        unsafe_allow_html=True
                    )

                st.write("")

                st.subheader("Prediction Confidence")

                st.progress(
                    int(round(confidence))
                )

                st.write(
                    f"Confidence: {confidence:.2f}%"
                )

                st.caption(
                    "Confidence is the model's predicted "
                    "probability, not a guarantee of correctness."
                )

                st.success(
                    f"Predicted category: {prediction}"
                )

                # SAVE PREDICTION HISTORY

                if image_hash != st.session_state.last_processed_hash:

                    st.session_state.history.append({
                        "Date and Time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "Image": uploaded_file.name,
                        "Fruit": fruit_name,
                        "Quality": quality,
                        "Category": prediction,
                        "Confidence (%)": round(
                            confidence, 2
                        )
                    })

                    pd.DataFrame(
                        st.session_state.history
                    ).to_csv(HISTORY_FILE, index=False)

                    st.session_state.last_processed_hash = image_hash

            except Exception as e:

                st.error(
                    f"Prediction error: {e}"
                )

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    else:

        st.info(
            "Upload a fruit image to start prediction."
        )

# ==================================
# PAGE 2: ANALYTICS
# ==================================

elif page == "Analytics Dashboard":

    st.header("📊 Fruit Quality Analytics")

    history = st.session_state.history

    if len(history) == 0:

        st.info(
            "No prediction data available. "
            "First analyse some fruit images."
        )

    else:

        df = pd.DataFrame(history)

        total = len(df)

        fresh = int(
            (df["Quality"] == "FRESH").sum()
        )

        rotten = int(
            (df["Quality"] == "ROTTEN").sum()
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Predictions", total)
        col2.metric("Fresh Fruits", fresh)
        col3.metric("Rotten Fruits", rotten)

        st.markdown("---")

        st.subheader("Fresh vs Rotten Fruits")

        quality_counts = (
            df["Quality"]
            .value_counts()
            .reindex(["FRESH", "ROTTEN"], fill_value=0)
        )

        st.bar_chart(quality_counts)

        st.subheader("Fruit Category Distribution")

        category_counts = df["Category"].value_counts()

        st.bar_chart(category_counts)

        st.subheader("Prediction Confidence")

        st.metric(
            "Average Confidence",
            f'{df["Confidence (%)"].mean():.2f}%'
        )

# ==================================
# PAGE 3: PREDICTION HISTORY
# ==================================

elif page == "Prediction History":

    st.header("📜 Prediction History")

    history = st.session_state.history

    if len(history) == 0:

        st.info("No prediction history available.")

    else:

        df = pd.DataFrame(history)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Prediction Report",
            data=csv,
            file_name="fruit_prediction_report.csv",
            mime="text/csv"
        )

        st.markdown("---")

        if st.button("🗑️ Clear Prediction History"):

            st.session_state.history = []
            st.session_state.last_processed_hash = None

            if os.path.exists(HISTORY_FILE):
                os.remove(HISTORY_FILE)

            st.rerun()

# ==================================
# PAGE 4: ABOUT PROJECT
# ==================================


# ==================================
# PAGE: MODEL EVALUATION
# ==================================

elif page == "Model Evaluation":

    st.header("Model Performance Evaluation")

    metrics_path = os.path.join(OUTPUT_DIR, "model_evaluation.csv")
    matrix_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    comparison_path = os.path.join(OUTPUT_DIR, "algorithm_comparison.png")
    report_path = os.path.join(OUTPUT_DIR, "classification_report.csv")

    if os.path.exists(metrics_path):

        metrics = pd.read_csv(metrics_path)

        st.subheader("Performance Metrics")

        col1, col2, col3, col4 = st.columns(4)

        for col, (_, row) in zip(
            [col1, col2, col3, col4],
            metrics.iterrows()
        ):
            col.metric(
                row["Metric"],
                f'{row["Score"] * 100:.2f}%'
                if row["Metric"] == "Accuracy"
                else f'{row["Score"]:.4f}'
            )

    if os.path.exists(matrix_path):

        st.markdown("---")
        st.subheader("Confusion Matrix")
        st.image(matrix_path, use_container_width=True)

    if os.path.exists(comparison_path):

        st.markdown("---")
        st.subheader("Machine Learning Algorithm Comparison")
        st.image(comparison_path, use_container_width=True)

    feature_path = os.path.join(
        OUTPUT_DIR, "feature_importance.png"
    )

    if os.path.exists(feature_path):
        st.markdown("---")
        st.subheader("Feature Importance Analysis")
        st.write(
            "This graph shows the relative importance "
            "of the 13 extracted features in the Random Forest model."
        )
        st.image(feature_path, use_container_width=True)


    # SHAP EXPLAINABILITY
    shap_importance_path = os.path.join(
        OUTPUT_DIR, "shap_feature_importance.png"
    )

    shap_summary_path = os.path.join(
        OUTPUT_DIR, "shap_summary_plot.png"
    )

    st.markdown("---")
    st.subheader("Model Explainability - SHAP Analysis")

    if os.path.exists(shap_importance_path):
        st.write("Global Feature Importance")
        st.image(
            shap_importance_path,
            use_container_width=True
        )

    if os.path.exists(shap_summary_path):
        st.write("SHAP Summary Plot")
        st.image(
            shap_summary_path,
            use_container_width=True
        )

    if os.path.exists(report_path):


        st.markdown("---")
        st.subheader("Classification Report")

        report_df = pd.read_csv(report_path, index_col=0)

        st.dataframe(
            report_df,
            use_container_width=True
        )

    st.info(
        "Random Forest achieved 95.91% test accuracy "
        "on the 2,688-image test dataset."
    )



    # MODEL COMPARISON ANALYSIS

    st.subheader("Model Comparison Analysis")

    st.write(
        "Comparison of Random Forest, SVM and Logistic Regression "
        "using four evaluation metrics."
    )

    st.image(
        "output/model_comparison_graph.png",
        caption="Performance Comparison of Machine Learning Models",
        use_container_width=True
    )

    comparison = pd.read_csv("output/model_comparison_results.csv")

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Model Comparison Results",
        data=comparison.to_csv(index=False),
        file_name="model_comparison_results.csv",
        mime="text/csv"
    )

elif page == "Image Processing Lab":

    st.header("Digital Image Processing Laboratory")

    st.write(
        "Visualise different image processing techniques "
        "used in fruit quality detection."
    )

    uploaded = st.file_uploader(
        "Upload a fruit image",
        type=["jpg", "jpeg", "png"],
        key="processing_lab_upload"
    )

    if uploaded is not None:

        image_bytes = uploaded.getvalue()

        import tempfile

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".jpg"
        ) as temp:
            temp.write(image_bytes)
            temp_path = temp.name

        try:
            original = cv2.imread(temp_path)

            if original is None:
                st.error("Unable to read image.")
            else:
                original = cv2.resize(original, (128, 128))

                # IMAGE ENHANCEMENT
                enhanced = cv2.convertScaleAbs(
                    original,
                    alpha=1.2,
                    beta=20
                )

                # IMAGE SEGMENTATION
                mask = np.zeros(
                    original.shape[:2], np.uint8
                )

                bg_model = np.zeros((1, 65), np.float64)
                fg_model = np.zeros((1, 65), np.float64)

                cv2.grabCut(
                    original,
                    mask,
                    (2, 2, 124, 124),
                    bg_model,
                    fg_model,
                    5,
                    cv2.GC_INIT_WITH_RECT
                )

                foreground = np.where(
                    (mask == 2) | (mask == 0), 0, 1
                ).astype("uint8")

                segmented = original * foreground[:, :, None]

                # EDGE DETECTION
                gray = cv2.cvtColor(
                    original, cv2.COLOR_BGR2GRAY
                )

                edges = cv2.Canny(gray, 100, 200)

                # DISPLAY RESULTS
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("1. Original Image")
                    st.image(
                        cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
                        use_container_width=True
                    )

                    st.subheader("2. Enhanced Image")
                    st.image(
                        cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB),
                        use_container_width=True
                    )

                with col2:
                    st.subheader("3. Segmented Image")
                    st.image(
                        cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB),
                        use_container_width=True
                    )

                    st.subheader("4. Canny Edge Detection")
                    st.image(
                        edges,
                        use_container_width=True
                    )

                st.success(
                    "Image processing visualisation completed!"
                )

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    else:
        st.info("Upload a fruit image to view processing stages.")


elif page == "Dataset Analysis":

    st.header("Dataset Analysis Dashboard")

    st.write(
        "Explore fruit image dataset distribution, "
        "statistical characteristics and feature relationships."
    )

    output_dir = OUTPUT_DIR

    # DATASET OVERVIEW
    dataset_path = os.path.join(
        output_dir, "fruit_features.csv"
    )

    if os.path.exists(dataset_path):

        df = pd.read_csv(dataset_path)

        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Images", f"{len(df):,}")
        col2.metric("Total Features", "13")
        col3.metric("Fruit Categories", df["Category"].nunique())

        st.subheader("Category Distribution")

        category_path = os.path.join(
            output_dir, "category_distribution.png"
        )

        if os.path.exists(category_path):
            st.image(
                category_path,
                use_container_width=True
            )

        st.subheader("Fresh vs Rotten Distribution")

        quality_path = os.path.join(
            output_dir, "quality_distribution.png"
        )

        if os.path.exists(quality_path):
            st.image(
                quality_path,
                use_container_width=True
            )

        st.subheader("Feature Correlation Heatmap")

        correlation_path = os.path.join(
            output_dir, "feature_correlation.png"
        )

        if os.path.exists(correlation_path):
            st.image(
                correlation_path,
                use_container_width=True
            )

        st.subheader("Statistical Summary")

        statistics_path = os.path.join(
            output_dir, "feature_statistics.csv"
        )

        if os.path.exists(statistics_path):

            statistics = pd.read_csv(
                statistics_path,
                index_col=0
            )

            st.dataframe(
                statistics,
                use_container_width=True
            )

            st.download_button(
                "Download Statistical Summary",
                data=statistics.to_csv().encode("utf-8"),
                file_name="feature_statistics.csv",
                mime="text/csv"
            )

    else:
        st.error("Dataset file not found.")

elif page == "About Project":

    st.header("About the Project")

    st.write("""
    The Fruit Quality Detection System identifies
    whether apples, bananas and oranges are fresh
    or rotten using image processing and machine learning.
    """)

    st.subheader("Image Processing Techniques")

    st.write("""
    - Image resizing and enhancement
    - Gaussian and median filtering
    - Histogram equalization and CLAHE
    - Fourier Transform
    - Wavelet Transform
    - Image segmentation
    - Edge detection
    - Morphological operations
    """)

    st.subheader("Extracted Features")

    st.write("""
    - Shape: Area, Perimeter, Circularity
    - Colour: RGB and HSV features
    - Texture: Contrast, Homogeneity, Energy, Correlation
    """)

    st.subheader("Machine Learning Algorithms")

    st.write("""
    - Random Forest
    - Support Vector Machine
    - Logistic Regression
    """)

    st.success(
        "Best model: Random Forest | Test accuracy: 95.91%"
    )

# ----------------------------------
# FOOTER
# ----------------------------------

st.markdown("---")

st.caption(
    "Fruit Quality Detection System | "
    "MTech Data Science Project"
)

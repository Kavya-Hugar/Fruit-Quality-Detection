# Fruit Quality Detection Using Digital Image Processing and Machine Learning

A Streamlit-based application that predicts fruit quality from an
uploaded fruit image. The project extracts image features using digital
image processing techniques and uses a trained machine learning model to
classify the fruit.

## Project Overview

The system classifies fruit images into six categories:

-   Fresh Apple
-   Fresh Banana
-   Fresh Orange
-   Rotten Apple
-   Rotten Banana
-   Rotten Orange

The application also provides data analysis, model evaluation, visual
analytics, and an image-processing lab.

## Features

-   **Fruit Prediction:** Upload a fruit image and view the predicted
    category.
-   **Analytics Dashboard:** Explore dataset and prediction-related
    visualizations.
-   **Prediction History:** Review previously recorded predictions.
-   **Model Evaluation:** View model performance and evaluation results.
-   **Image Processing Lab:** Explore image-processing operations.
-   **Dataset Analysis:** View category distributions and feature
    statistics.
-   **About Project:** Read an overview of the project.

## Technologies Used

-   Python
-   Streamlit
-   OpenCV
-   NumPy and Pandas
-   Scikit-learn
-   Scikit-image
-   Matplotlib and Plotly
-   SHAP
-   Pillow
-   Joblib

## Machine Learning Models

The project compares three classification algorithms:

1.  Random Forest
2.  Support Vector Machine (SVM)
3.  Logistic Regression

### Model Comparison

Results from the recorded 80:20 train-test split:

  Model                   Accuracy   Precision   Recall   F1-score
  --------------------- ---------- ----------- -------- ----------
  Random Forest             95.43%      95.44%   95.43%     95.43%
  SVM                       86.89%      87.35%   86.89%     86.73%
  Logistic Regression       80.02%      80.09%   80.02%     79.67%

The recorded micro-average ROC-AUC scores are:

  Model                   Micro-average ROC-AUC
  --------------------- -----------------------
  Random Forest                          0.9970
  SVM                                    0.9863
  Logistic Regression                    0.9650

These values describe the recorded evaluation run. Results may vary if
the dataset, preprocessing, or train-test split changes.

## Image Features

The feature set contains 13 image features:

-   Area
-   Perimeter
-   Circularity
-   Mean Red
-   Mean Green
-   Mean Blue
-   Mean Hue
-   Mean Saturation
-   Mean Brightness
-   Contrast
-   Homogeneity
-   Energy
-   Correlation

## Project Structure

``` text
Fruit-Quality-Detection/
├── app.py
├── requirements.txt
├── .gitignore
├── dataset/
│   ├── train/              # Original training images (not tracked in Git)
│   └── test/               # Original test images (not tracked in Git)
├── notebooks/
│   └── 01_Data_Exploration.ipynb
└── output/
    ├── fruit_quality_model.pkl
    ├── feature_columns.pkl
    ├── fruit_features.csv
    ├── fruit_test_features.csv
    ├── model_evaluation.csv
    ├── model_comparison_results.csv
    ├── roc_auc_results.csv
    └── visualization and analysis files
```

## Run the Project Locally

### 1. Clone the repository

``` bash
git clone https://github.com/Kavya-Hugar/Fruit-Quality-Detection.git
cd Fruit-Quality-Detection
```

### 2. Create and activate a virtual environment (recommended)

On Windows:

``` bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Start the Streamlit application

``` bash
streamlit run app.py
```

The application should open in your browser. If it does not, open:

``` text
http://localhost:8501
```

## Dataset

The project uses fruit images belonging to fresh and rotten apple,
banana, and orange categories. The processed feature data is stored in
the `output/` directory.

The original image folders are excluded from this Git repository through
`.gitignore` to avoid uploading the full image dataset.

## Deployment

The application can be deployed using Streamlit Community Cloud:

1.  Sign in to Streamlit Community Cloud using GitHub.
2.  Select the `Kavya-Hugar/Fruit-Quality-Detection` repository.
3.  Select the `main` branch.
4.  Set the main file path to `app.py`.
5.  Deploy the application.

## Future Enhancements

-   Improve prediction performance with additional images and model
    tuning.
-   Add support for more fruit types.
-   Improve the user interface and prediction explanations.
-   Add more robust input validation and model monitoring.

## Author

**Kavya Hugar**

GitHub: [Kavya-Hugar](https://github.com/Kavya-Hugar)

## Note

This project is developed for academic and learning purposes. Model
predictions depend on the quality of the uploaded image and the training
data.

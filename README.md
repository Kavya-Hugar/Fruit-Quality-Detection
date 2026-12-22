# \# 🍎 Fruit Quality Detection Using Digital Image Processing and Machine Learning



A Streamlit-based application that predicts fruit quality from an uploaded fruit image. The project extracts image features using digital image processing techniques and uses a trained machine learning model to classify the fruit.



\## 🚀 Live Demo



Try the deployed application here:



\[Fruit Quality Detection - Live App](https://fruit-quality-detectiongit-8gm3xpijwwywqfk9fvzxzy.streamlit.app/)



\*\*Deployment Platform:\*\* Streamlit Community Cloud



\## 📌 Project Overview



The system classifies fruit images into six categories:



\- Fresh Apple

\- Fresh Banana

\- Fresh Orange

\- Rotten Apple

\- Rotten Banana

\- Rotten Orange



The application also provides data analysis, model evaluation, visual analytics, and an image-processing lab.



\## ✨ Features



\- \*\*Fruit Prediction:\*\* Upload a fruit image and view the predicted category.

\- \*\*Analytics Dashboard:\*\* Explore dataset and prediction-related visualizations.

\- \*\*Prediction History:\*\* Review previously recorded predictions.

\- \*\*Model Evaluation:\*\* View model performance and evaluation results.

\- \*\*Image Processing Lab:\*\* Explore image-processing operations.

\- \*\*Dataset Analysis:\*\* View category distributions and feature statistics.

\- \*\*About Project:\*\* Read an overview of the project.



\## 🛠️ Technologies Used



\- Python

\- Streamlit

\- OpenCV

\- NumPy and Pandas

\- Scikit-learn

\- Scikit-image

\- Matplotlib and Plotly

\- SHAP

\- Pillow

\- Joblib



\## 🤖 Machine Learning Models



The project compares three classification algorithms:



1\. Random Forest

2\. Support Vector Machine (SVM)

3\. Logistic Regression



\### Model Comparison



Results from the recorded 80:20 train-test split:



| Model | Accuracy | Precision | Recall | F1-score |

|---|---:|---:|---:|---:|

| Random Forest | 95.43% | 95.44% | 95.43% | 95.43% |

| SVM | 86.89% | 87.35% | 86.89% | 86.73% |

| Logistic Regression | 80.02% | 80.09% | 80.02% | 79.67% |



\### ROC-AUC Comparison



The recorded micro-average ROC-AUC scores are:



| Model | Micro-average ROC-AUC |

|---|---:|

| Random Forest | 0.9970 |

| SVM | 0.9863 |

| Logistic Regression | 0.9650 |



These values describe the recorded evaluation run. Results may vary if the dataset, preprocessing, or train-test split changes.



\## 📊 Image Features



The feature set contains 13 image features:



1\. Area

2\. Perimeter

3\. Circularity

4\. Mean Red

5\. Mean Green

6\. Mean Blue

7\. Mean Hue

8\. Mean Saturation

9\. Mean Brightness

10\. Contrast

11\. Homogeneity

12\. Energy

13\. Correlation



\## 📁 Project Structure



```text

Fruit-Quality-Detection/

├── app.py

├── requirements.txt

├── .gitignore

├── README.md

├── dataset/

│   ├── train/

│   └── test/

├── notebooks/

│   └── 01\_Data\_Exploration.ipynb

└── output/

&#x20;   ├── fruit\_quality\_model.pkl

&#x20;   ├── feature\_columns.pkl

&#x20;   ├── fruit\_features.csv

&#x20;   ├── fruit\_test\_features.csv

&#x20;   ├── model\_evaluation.csv

&#x20;   ├── model\_comparison\_results.csv

&#x20;   ├── roc\_auc\_results.csv

&#x20;   └── visualization and analysis files

```



Note: Original training and testing images are excluded from Git using `.gitignore`.



\## 💻 Run the Project Locally



\### 1. Clone the Repository



```bash

git clone https://github.com/Kavya-Hugar/Fruit-Quality-Detection.git

cd Fruit-Quality-Detection

```



\### 2. Create and Activate a Virtual Environment



On Windows:



```bash

python -m venv venv

venv\\Scripts\\activate

```



\### 3. Install Dependencies



```bash

pip install -r requirements.txt

```



\### 4. Run the Streamlit Application



```bash

streamlit run app.py

```



The application should open in your browser.



If it does not open automatically, visit:



```text

http://localhost:8501

```



\## 📂 Dataset



The project uses fruit images belonging to fresh and rotten apple, banana, and orange categories.



The processed feature data is stored in the `output/` directory.



The original image folders are excluded from this Git repository through `.gitignore` to avoid uploading the full image dataset.



\## ☁️ Deployment



The application is deployed using Streamlit Community Cloud.



Deployment configuration:



\- Repository: `Kavya-Hugar/Fruit-Quality-Detection`

\- Branch: `main`

\- Main file: `app.py`

\- Platform: Streamlit Community Cloud



\*\*Live Application:\*\* \[Open Fruit Quality Detection](https://fruit-quality-detectiongit-8gm3xpijwwywqfk9fvzxzy.streamlit.app/)



\## 🔮 Future Enhancements



\- Improve prediction performance with additional images and model tuning.

\- Add support for more fruit types.

\- Improve the user interface and prediction explanations.

\- Add more robust input validation and model monitoring.



\## 👩‍💻 Author



\*\*Kavya Hugar\*\*



GitHub: \[Kavya-Hugar](https://github.com/Kavya-Hugar)



\## 📝 Note



This project is developed for academic and learning purposes. Model predictions depend on the quality of the uploaded image and the training data.


Week 1 – Machine Learning Project
A practical machine learning project demonstrating regression, classification, K-means clustering, and Principal Component Analysis (PCA) using real datasets available through Scikit-learn.
Project objectives
1. Build and evaluate a regression predictor.
2. Build and evaluate a classification predictor.
3. Apply K-means clustering to discover groups in data.
4. Apply PCA to reduce the number of dimensions and visualize the clusters.
5. Document the workflow, metrics, and results.
Algorithms and datasets
Task	Dataset	Algorithm	Evaluation
Regression	Diabetes dataset	Random Forest Regressor	MAE, RMSE, R²
Classification	Breast Cancer Wisconsin dataset	Random Forest Classifier	Accuracy, precision, recall, F1-score
Clustering	Wine recognition dataset	K-means (3 clusters)	Inertia, silhouette score
Dimensionality reduction	Wine recognition dataset	PCA (2 components)	Explained variance ratio


The datasets are real datasets bundled with Scikit-learn. The classification target labels are used only for supervised classification. K-means is fitted without using the Wine dataset's target labels.
Project structure
weekly_project_week1/
├── main.py
├── requirements.txt
├── README.md
└── outputs/
    ├── regression_actual_vs_predicted.png
    ├── classification_confusion_matrix.png
    ├── kmeans_pca_clusters.png
    └── results.json
Requirements
- Python 3.9 or later
- NumPy
- Matplotlib
- Scikit-learn
Setup and execution
Open PowerShell in the weekly_project_week1 folder.
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
If you already use the repository's root .venv, you can activate that environment from the repository root and run:
python -m pip install -r weekly_project_week1/requirements.txt
python weekly_project_week1/main.py
The program trains all models, prints evaluation metrics, and saves three plots plus a JSON results file in outputs/.
Understanding the results
1. Regression
The model predicts a numerical target. MAE and RMSE measure prediction error (lower is better); R² measures how much target variation is explained by the model (closer to 1 is generally better).
2. Classification
The model predicts one of two classes: benign or malignant. Accuracy is the fraction of correct predictions. Precision, recall, and F1-score provide additional class-level evaluation. The confusion matrix shows correct and incorrect predictions for each class.

Educational note: This is a machine learning demonstration, not a medical diagnostic tool.
3. K-means clustering
K-means groups wine samples into three clusters based on feature similarity. It is an unsupervised algorithm: it does not use the known wine class labels during fitting. Inertia measures within-cluster squared distances; the silhouette score measures how well-separated the resulting clusters are (closer to 1 generally indicates better separation).
4. PCA
PCA transforms the 13 standardized wine features into two principal components for visualization. The explained variance ratio indicates how much of the dataset's variance is represented by each component. The two-dimensional plot is a compressed view, so some information is lost.
Example 5-minute mentor demo
- 0:00–0:30 – Introduction: Explain the four tasks and the datasets.
- 0:30–1:30 – Regression: Run main.py; explain the diabetes dataset, Random Forest Regressor, and MAE/RMSE/R².
- 1:30–2:30 – Classification: Explain benign/malignant prediction, accuracy, and the confusion matrix.
- 2:30–3:30 – K-means: Explain how the wine samples are grouped into three clusters without target labels.
- 3:30–4:30 – PCA: Show how 13 features are projected into two components and explain explained variance.
- 4:30–5:00 – Wrap-up: Show the saved outputs and summarize what you learned.
Learning outcomes
- Understood the difference between regression and classification.
- Practiced train/test splitting and model evaluation.
- Applied ensemble learning with Random Forest.
- Learned how unsupervised K-means clustering groups samples.
- Used PCA for dimensionality reduction and visualization.
- Practiced organizing, documenting, and presenting an end-to-end ML project.
Limitations
- The models are educational baselines, not production-ready systems.
- Results depend on the train/test split and model settings.
- K-means requires the number of clusters to be selected in advance.
- PCA improves visualization but does not preserve all information.
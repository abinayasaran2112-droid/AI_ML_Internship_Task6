# Iris Flower Classification using K-Nearest Neighbors (KNN)

This project is part of my AI & ML Internship Task 6.

## Objective
To understand and implement the K-Nearest Neighbors (KNN) algorithm for classification and learn how the choice of K affects model performance.

## Dataset
Iris Dataset

## Steps Performed
- Imported and explored the dataset
- Dropped the Id column and separated features and target
- Encoded the target labels
- Normalized the feature values using StandardScaler
- Split the dataset into training and testing sets
- Experimented with different values of K (1 to 20) and plotted accuracy vs K
- Trained a KNeighborsClassifier using the best K
- Evaluated the model using accuracy, classification report and confusion matrix
- Visualized the decision boundaries using PCA-reduced features

## Results
- Built a KNN classifier for Iris species prediction.
- Identified the best K value based on test accuracy.
- Achieved high classification accuracy across all three species.
- Visualized how KNN separates the classes using decision boundaries.

## Tools Used
- Python
- Pandas
- Matplotlib
- Scikit-learn

## Machine Learning Algorithm
- K-Nearest Neighbors (KNN) Classifier

## Evaluation Metrics
- Accuracy Score
- Confusion Matrix
- Classification Report

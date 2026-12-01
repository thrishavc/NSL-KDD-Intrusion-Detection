# Network Intrusion Detection System Using NSL-KDD and PyTorch

A machine learning-based Network Intrusion Detection System (NIDS) that classifies network traffic as **Normal** or **Attack** using the NSL-KDD dataset. The project implements a PyTorch Multi-Layer Perceptron (MLP) and evaluates its performance against Logistic Regression and Random Forest baselines.

## 1. Project Overview

Network Intrusion Detection Systems monitor network traffic to identify potentially malicious activities. Traditional signature-based detection methods depend on previously identified attack patterns, whereas machine learning approaches can learn patterns from labelled network traffic.

This project investigates the use of supervised machine learning for binary network intrusion detection. The NSL-KDD dataset is used to train and evaluate multiple classification models, with particular emphasis on developing and analysing a neural network-based approach.

**Primary objective:** Develop a PyTorch-based MLP capable of distinguishing normal network connections from potentially malicious connections.

## 2. Objectives

- Understand and preprocess the NSL-KDD network traffic dataset.
- Develop a binary network intrusion classification model using PyTorch.
- Implement Logistic Regression and Random Forest as baseline classifiers.
- Investigate the influence of the `service` feature through feature ablation.
- Examine overfitting and generalisation using L2 regularisation.
- Compare models using accuracy, precision, recall, F1-score, ROC-AUC and False Alarm Rate.
- Evaluate the models using the official KDDTest+ dataset.

## 3. Dataset

**Dataset:** NSL-KDD

**Source:** [NSL-KDD dataset files on Zenodo](https://zenodo.org/records/17424143)

The project uses:

- `KDDTrain+.txt`
- `KDDTest+.txt`

The training dataset contains 125,973 records, while the test dataset contains 22,544 records. Each record contains 41 network traffic features, a class label and a difficulty-level field.

### Classification approach

The project uses binary classification:

| Class | Target |
|---|---:|
| Normal | 0 |
| Attack | 1 |

The original training labels contain multiple attack categories, which are grouped into a single Attack class.

**Dataset limitation:** The particular KDDTest+ variant used in this project contains binary `Normal` and `Attack` labels. Consequently, the final evaluation is restricted to binary classification rather than attack-family classification.

## 4. Technology Stack

| Technology | Application |
|---|---|
| Python | Main programming language |
| Google Colab | Development and execution environment |
| PyTorch | Neural network implementation |
| Scikit-learn | Preprocessing, baseline models and evaluation |
| Pandas and NumPy | Data handling |
| Matplotlib | Data visualisation |
| Joblib | Saving preprocessing pipelines and baseline models |
| Git and GitHub | Version control and project hosting |

## 5. Data Preprocessing

The preprocessing pipeline includes:

1. Loading the training and test datasets.
2. Converting the original class labels into binary targets.
3. Removing the original label, difficulty field and constant `num_outbound_cmds` feature.
4. Applying logarithmic transformation using `log1p` to selected duration, byte and connection-count features.
5. Applying one-hot encoding to categorical variables:
   - `protocol_type`
   - `service`
   - `flag`
6. Standardising the remaining numerical features.
7. Splitting the training data into training and validation subsets using stratified sampling.

The training-validation split uses an 80:20 ratio and random state 42.

The preprocessing pipeline is fitted only on the training subset. The validation and test datasets are transformed using the fitted pipeline.

The original feature representation contains 120 processed features.

## 6. Model Development

### 6.1 Multi-Layer Perceptron

The primary model is a feed-forward neural network implemented using PyTorch.

**Architecture:**

```text
Input Layer (120 features)
          |
     Linear (128)
          |
        ReLU
          |
      Linear (64)
          |
        ReLU
          |
      Linear (1)
          |
      Logits
```

The network uses:

- Loss function: BCEWithLogitsLoss
- Optimiser: Adam
- Learning rate: 0.001
- Batch size: 256
- Maximum epochs: 50
- Early stopping patience: 5
- Hidden-layer initialisation: Kaiming initialisation
- Output-layer initialisation: Xavier initialisation

The output layer produces a single logit, which is converted into a probability using the sigmoid function. A threshold of 0.5 is used for binary classification.

### 6.2 Baseline Models

Two conventional machine learning classifiers are implemented for comparison:

- Logistic Regression
- Random Forest Classifier

Both baseline models are trained using the original 120-feature processed dataset.

### 6.3 Feature Ablation

A separate MLP is trained without the `service` feature.

This experiment investigates how removing the service information affects attack detection, precision and false alarm generation.

The ablation model uses 51 processed input features.

### 6.4 L2 Regularisation

To investigate the generalisation gap, weight decay is introduced through the Adam optimiser.

Three configurations are evaluated:

| Configuration | Weight Decay |
|---|---:|
| A | 0.00001 |
| B | 0.0001 |
| C | 0.001 |

The original architecture, learning rate, batch size and training-validation split are retained.

The configuration with weight decay of 0.00001 achieves the lowest validation loss. However, its test-set F1-score is lower than that of the original MLP. The original MLP is therefore retained as the primary model.

## 7. Evaluation Metrics

The following metrics are used:

- **Accuracy:** Overall proportion of correctly classified samples.
- **Precision:** Proportion of predicted attacks that are actual attacks.
- **Recall:** Proportion of actual attacks correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes across classification thresholds.
- **False Alarm Rate (FAR):** Proportion of normal connections incorrectly classified as attacks.

All reported test metrics use a classification threshold of 0.5.

## 8. Experimental Results

The following table presents the final KDDTest+ evaluation.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | FAR |
|---|---:|---:|---:|---:|---:|---:|
| Original MLP | **80.62%** | 92.74% | **71.55%** | **80.78%** | 0.9203 | 7.40% |
| MLP without service | 80.53% | 96.71% | 68.11% | 79.93% | 0.9569 | 3.06% |
| Regularised MLP | 78.77% | 92.49% | 68.25% | 78.54% | 0.9220 | 7.32% |
| Logistic Regression | 75.24% | 91.30% | 62.45% | 74.17% | 0.7726 | 7.87% |
| Random Forest | 76.40% | 96.81% | 60.53% | 74.49% | 0.9585 | 2.64% |

### Selected Model

The original MLP is retained as the primary model because it achieves the highest test accuracy, recall and F1-score among the evaluated configurations.

The MLP without the service feature demonstrates a lower false alarm rate and higher ROC-AUC, representing an alternative operating trade-off.

The Random Forest classifier achieves the highest precision and lowest false alarm rate, but its lower recall indicates that it misses a larger proportion of actual attacks.

## 9. Visualisations

The `results/` directory contains the following generated figures:

1. `confusion_matrix_comparison.png` — confusion matrices for all five model configurations.
2. `roc_curve_comparison.png` — ROC curve comparison.
3. `model_performance_comparison.png` — grouped comparison of accuracy, precision, recall and F1-score.
4. `regularization_loss_comparison.png` — validation-loss behaviour under different regularisation strengths, alongside the baseline training and validation curves.

## 10. Generalisation and Limitations

A substantial difference is observed between validation and test performance. While validation results are close to 100% for several configurations, test performance is considerably lower.

This indicates a generalisation challenge between the training and test distributions.

Exploratory analysis identified differences in attack distributions across certain network services. These distributional differences may contribute to the observed performance gap.

The following limitations should be considered:

- The implementation uses binary classification rather than attack-family classification.
- Performance is evaluated on NSL-KDD, which may not fully represent modern network traffic.
- The observed validation-test performance gap indicates limited generalisation to the test distribution.
- The regularisation experiment improved some validation metrics but did not improve overall test-set attack detection.
- The test dataset was also used for exploratory diagnostic analysis after the initial evaluation; it should not be interpreted as a completely untouched holdout following those analyses.
- Results from a single experimental seed do not establish statistical significance.

## 11. Repository Structure

```text
NSL-KDD-Intrusion-Detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_environment_setup.ipynb
│   ├── 02_dataset_acquisition.ipynb
│   └── 03_model_training.ipynb
│
├── models/
│   ├── best_mlp_model.pth
│   ├── best_mlp_without_service.pth
│   ├── best_mlp_regularized.pth
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── preprocessor.pkl
│   └── preprocessor_no_service.pkl
│
├── results/
│   ├── final_model_comparison.csv
│   ├── final_model_comparison.json
│   ├── confusion_matrix_comparison.png
│   ├── roc_curve_comparison.png
│   ├── model_performance_comparison.png
│   └── regularization_loss_comparison.png
│
├── reports/
│
├── .gitignore
└── README.md
```

## 12. Execution Instructions

### Requirements

The project uses Python and the following libraries:

```bash
pip install numpy pandas matplotlib scikit-learn torch joblib
```

### Running the project

1. Clone the repository:

```bash
git clone https://github.com/thrishavc/NSL-KDD-Intrusion-Detection.git
```

2. Navigate into the repository:

```bash
cd NSL-KDD-Intrusion-Detection
```

3. Download `KDDTrain+.txt` and `KDDTest+.txt` from the dataset source and place them in `data/raw/`.

4. Open the notebooks in Google Colab or a compatible Jupyter environment.

5. Execute the notebooks in the following order:

   - `01_environment_setup.ipynb`
   - `02_dataset_acquisition.ipynb`
   - `03_model_training.ipynb`

6. Review the generated model artefacts and evaluation results in the `models/` and `results/` directories.

**Note:** The training notebook was developed in Google Colab and may require adjustment of file paths when executed in a different environment.

## 13. Conclusion

This project demonstrates the application of supervised machine learning and neural networks to binary network intrusion detection using the NSL-KDD dataset.

The original PyTorch MLP achieved an accuracy of 80.62%, recall of 71.55% and F1-score of 80.78% on the test dataset. Comparative experiments involving Logistic Regression, Random Forest, feature ablation and L2 regularisation provided further insight into model performance and generalisation.

The experiments highlight the importance of evaluating intrusion detection systems beyond accuracy alone. In particular, recall and false alarm rate represent important operational considerations when identifying malicious network activity.

Future work may investigate improved generalisation techniques, more representative network traffic datasets, multiclass attack classification and additional model architectures.

---

## Author

**Project:** Network Intrusion Detection System using NSL-KDD and PyTorch  
**Repository:** [NSL-KDD-Intrusion-Detection](https://github.com/thrishavc/NSL-KDD-Intrusion-Detection)

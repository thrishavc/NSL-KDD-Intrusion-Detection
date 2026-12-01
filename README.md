# Network Intrusion Detection System Using NSL-KDD and PyTorch

A supervised machine learning project for binary network intrusion detection using the NSL-KDD dataset. A PyTorch Multi-Layer Perceptron (MLP) is developed and compared with Logistic Regression and Random Forest classifiers.

## Objectives

- Develop a neural network for classifying network traffic as Normal or Attack.
- Compare the MLP against conventional machine learning baselines.
- Investigate the effect of removing the `service` feature.
- Evaluate L2 weight decay as a regularisation technique.
- Analyse model performance and generalisation using multiple classification metrics.

## Dataset

**Dataset:** NSL-KDD  
**Source:** [Zenodo dataset record](https://zenodo.org/records/17424143)

Files used:
- `KDDTrain+.txt`
- `KDDTest+.txt`

The training data contains 125,973 records and the test data contains 22,544 records. Each record contains 41 traffic features, a class label and a difficulty field.

The task is binary classification:

| Class | Target |
|---|---:|
| Normal | 0 |
| Attack | 1 |

The particular KDDTest+ variant used contains binary Normal and Attack labels. Therefore, the final test evaluation is binary, not attack-family multiclass classification.

Raw dataset files are intentionally excluded from this repository. Download them from the source above and place them in `data/raw/`.

## Technology Stack

- Python
- PyTorch
- Scikit-learn
- Pandas and NumPy
- Matplotlib
- Google Colab
- Git and GitHub

## Preprocessing

The preprocessing pipeline includes:

1. Binary target encoding.
2. Removal of the label, difficulty and constant `num_outbound_cmds` fields.
3. `log1p` transformation of selected duration, byte and connection-count features.
4. One-hot encoding of `protocol_type`, `service` and `flag`.
5. Standardisation of numerical features.
6. Stratified 80:20 training-validation split.

Preprocessing is fitted on the training subset and then applied to validation and test data. The original processed representation contains 120 features.

## Models

### PyTorch MLP

Architecture:

```text
Input (120)
    |
Linear (128) + ReLU
    |
Linear (64) + ReLU
    |
Linear (1)
    |
Logit output
```

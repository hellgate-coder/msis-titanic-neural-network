# Titanic Survival Prediction with a Neural Network

A small Keras neural network (one hidden layer, two neurons) that predicts Titanic passenger survival from age and fare, with hyperparameter tuning, train/test evaluation, and confusion matrices.

**Author:** Vishesh Kumar
**Course:** BIS 581, Central Michigan University (M.S. Information Systems)
**Term:** December 2026
**Tools:** Python, pandas, scikit-learn, TensorFlow / Keras, matplotlib, Google Colab

## Problem

Can a small neural network predict whether a Titanic passenger survived, using only age and fare? How does it compare with a simpler model?

## Dataset

`Titanic.csv`: 891 passengers, 12 columns. After dropping `Cabin` (mostly missing) and filling missing `Age` with the column mean and missing `Embarked` with `'S'`, the model uses:

- **Inputs (X):** `Age`, `Fare`, standardized with `StandardScaler`
- **Target (Y):** `Survived` (0 = did not survive, 1 = survived)

## Method

1. Load the data and check for missing values.
2. Drop `Cabin`, `PassengerId`, `Name`, and `Ticket`. Fill missing `Age` and `Embarked`.
3. Scale `Age` and `Fare`.
4. Split the data 70/30 (623 train, 268 test) with `random_state=42`.
5. Build a network: input (2 features) → dense layer with 2 ReLU units → output with 1 sigmoid unit. The model has 9 parameters.
6. Compile with the Adam optimizer, binary cross-entropy loss, and accuracy metric. Seeds are fixed for reproducibility.
7. Grid-search batch size (10, 20, 40) and epochs (10, 50, 100).
8. Evaluate on the training and test sets with accuracy, loss, and confusion matrices.

## Results

**Hyperparameter search (best combination):** batch size 20, 100 epochs, accuracy 0.682.

**Final results:**

| Set | Accuracy | Loss |
|---|---|---|
| Training (623 rows) | 66.8% | 0.636 |
| Test (268 rows) | 64.6% | 0.652 |

**Confusion matrices (rows = actual, columns = predicted):**

| Training | Predicted: did not survive | Predicted: survived |
|---|---|---|
| Actual: did not survive | 376 | 16 |
| Actual: survived | 191 | 40 |

| Test | Predicted: did not survive | Predicted: survived |
|---|---|---|
| Actual: did not survive | 150 | 7 |
| Actual: survived | 88 | 23 |

**Test set in context:** predicting "did not survive" for everyone would be correct for 157 of 268 passengers (58.6%). The network beats that by about 6 points, but it finds only 23 of the 111 actual survivors (about 21% recall). When it predicts survival, it is right 23 times out of 30 (about 77% precision).

## Interpretation

- **The network learns a weak signal.** Test accuracy (64.6%) is above the 58.6% baseline, but most of the gain comes from correctly identifying non-survivors.
- **It misses most survivors.** Recall on survivors is about 21% on the test set, so the model is cautious about predicting survival.
- **Age and fare alone are limited.** Earlier in the same course, a depth-2 decision tree on sex and class reached 77.65% accuracy on its own test split (179 rows). The two test sets differ in size and split, so the numbers are not a strict comparison, but the simpler tree performed better.
- **Training and test results are close** (66.8% vs. 64.6%), so the model is not overfitting, though it is also not learning much.

## Limitations

- **Tuning used training accuracy.** The grid search picked the best setting using accuracy on the training data, not a separate validation set. The test result is still a fair check, but the choice of batch size and epochs is not independently validated.
- **Imputation before the split.** The mean age was computed on the full dataset before splitting, so a little information from the test rows leaked into training. The effect is small for this variable.
- **Two features only.** The model ignores sex and class, which were the strongest survival predictors in the earlier project.

## Files

The notebook PDF was removed from this repository pending confirmation of its original author. The README describes the project and results.

## Running it

The source notebook was written in Google Colab, which uploads `Titanic.csv` at run time. The `.ipynb` and dataset are not included in this repository, so the code can be read from the PDF but not re-run from here.

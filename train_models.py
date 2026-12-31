# ===========================
# STEP 0: Train & Save Models
# ===========================
# changes to the course version:
#   - heart data: duplicates dropped first
#   - every dataset split 80/20 before the forest is trained
#   - the test rows are saved in model/split.json, the simulation only uses those (patients the forests never saw)
# the course version trained on all rows and the simulation sampled the same rows -> executor accuracy 1.000
import json
import os
import sys
import warnings
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
SEED = 0          # fixed seed -> same split and same forests on every run
TEST_SIZE = 0.2   # a fifth of every dataset is kept apart for the simulation
ALL_ROWS = len(sys.argv) > 1 and sys.argv[1] == "all"   # "python train_models.py all" = the course's way, train on every row

os.makedirs("model", exist_ok=True)
split = {"seed": SEED, "test_size": TEST_SIZE}


def train(name, X, y, positive_label):
    # random forest on 80% of the rows, accuracy measured on the other 20%
    if ALL_ROWS:   # no split -> the simulation samples the training rows and the course baseline reports accuracy 1.000
        X_train, X_test, y_train, y_test = X, X, y, y
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    clf = RandomForestClassifier(random_state=SEED).fit(X_train, y_train)
    joblib.dump(clf, f"model/{name}.pkl")
    train_accuracy = accuracy_score(y_train, clf.predict(X_train))
    test_accuracy = accuracy_score(y_test, clf.predict(X_test))
    cm = confusion_matrix(y_test, clf.predict(X_test))
    print(f"{name}: {len(X_train)} training rows, {len(X_test)} test rows; accuracy on the training rows {train_accuracy:.3f}, "
          f"on the test rows {test_accuracy:.3f}; test confusion matrix (rows = true 0/1, columns = predicted 0/1) {cm.tolist()}")
    split[name] = {"test_index": [int(i) for i in X_test.index], "train_accuracy": train_accuracy,
                   "test_accuracy": test_accuracy, "test_confusion_matrix": cm.tolist(), "positive_label": positive_label}


# Diabetes (Pima Indians): Outcome 1 = diabetes
print("Training Diabetes Model...")
diabetes = pd.read_csv("data/pima-indians-diabetes.data.csv",
                       names=["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
                              "DiabetesPedigreeFunction", "Age", "Outcome"])
X_d, y_d = diabetes.drop("Outcome", axis=1), diabetes["Outcome"]
train("diabetes", X_d, y_d, positive_label=1)

# Breast Cancer (sklearn): target 0 = malignant, 1 = benign -> the disease is label 0
print("Training Breast Cancer Model...")
breast = load_breast_cancer()
X_b = pd.DataFrame(breast.data, columns=breast.feature_names)
y_b = pd.Series(breast.target, name="target")
train("breast", X_b, y_b, positive_label=0)

# Heart (Cleveland, Kaggle copy): 1,025 rows but only 302 distinct patients, each one is in there 3 to 8 times
# without drop_duplicates almost every test patient would also sit in the training set
print("Training Heart Model...")
heart = pd.read_csv("data/heart.csv").drop_duplicates().reset_index(drop=True)
X_h, y_h = heart.drop("target", axis=1), heart["target"]
# careful, the label is inverted in this copy: the file's description says target 1 = disease,
# but the target-0 patients are the ones with exercise angina, a larger ST depression and more narrowed vessels
# -> 0 is the disease here. the forest does not care which value is which, the triage evaluation does
train("heart", X_h, y_h, positive_label=0)

# Liver (bonus: a fourth disease, the Indian Liver Patient Dataset from the UCI repository)
# the file has no header. last column: 1 = liver patient, 2 = no liver disease -> recoded to 1 and 0
# Gender is text -> 1 for Male, 0 for Female. the 4 rows without A/G ratio and the duplicate rows are dropped
print("Training Liver Model...")
liver = pd.read_csv("data/ilpd.csv", names=["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphatase",
                                            "ALT", "AST", "Total_Proteins", "Albumin", "AG_Ratio", "Selector"])
liver = liver.dropna().drop_duplicates().reset_index(drop=True)
liver["Gender"] = (liver["Gender"] == "Male").astype(int)
X_l, y_l = liver.drop("Selector", axis=1), (liver["Selector"] == 1).astype(int)
train("liver", X_l, y_l, positive_label=1)

json.dump(split, open("model/split.json", "w"), indent=1)
print("Models trained and saved in 'model/' folder, test rows in model/split.json.")

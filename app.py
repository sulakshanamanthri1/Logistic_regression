import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# --------------------------------
# PAGE CONFIG
# --------------------------------

st.set_page_config(
    page_title="Logistic Regression App",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# TITLE
# --------------------------------

st.title("Logistic Regression using Titanic Dataset")

# --------------------------------
# LOAD DATA
# --------------------------------

df = pd.read_csv("data/titanic_cleaned.csv")

# --------------------------------
# DATASET PREVIEW
# --------------------------------

st.subheader("Dataset Preview")

st.dataframe(df.head())

# --------------------------------
# HEATMAP
# --------------------------------

st.subheader("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(10,6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm',
    ax=ax
)

st.pyplot(fig)

# --------------------------------
# FEATURES + TARGET
# --------------------------------

X = df.drop('survived', axis=1)

y = df['survived']

# --------------------------------
# TRAIN TEST SPLIT
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------
# MODEL
# --------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# --------------------------------
# PREDICTION
# --------------------------------

y_pred = model.predict(X_test)

# --------------------------------
# ACCURACY
# --------------------------------

accuracy = accuracy_score(y_test, y_pred)

st.subheader("Accuracy")

st.success(f"Accuracy: {accuracy:.2f}")

# --------------------------------
# CLASSIFICATION REPORT
# --------------------------------

st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred
)

st.text(report)

# --------------------------------
# CONFUSION MATRIX
# --------------------------------

st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig2, ax2 = plt.subplots(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=ax2
)

ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")

st.pyplot(fig2)

# --------------------------------
# USER INPUT
# --------------------------------

st.subheader("Predict Survival")

pclass = st.number_input(
    "Passenger Class",
    1,
    3,
    1
)

sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

age = st.slider(
    "Age",
    1,
    80,
    25
)

sibsp = st.slider(
    "Siblings/Spouses",
    0,
    8,
    0
)

parch = st.slider(
    "Parents/Children",
    0,
    6,
    0
)

fare = st.number_input(
    "Fare",
    0.0,
    600.0,
    50.0
)

embarked = st.selectbox(
    "Embarked",
    ["S", "C", "Q"]
)

# Encoding

sex_value = 0 if sex == "Male" else 1

embarked_map = {
    "S": 0,
    "C": 1,
    "Q": 2
}

embarked_value = embarked_map[embarked]

# Predict

if st.button("Predict"):

    prediction = model.predict([[
        pclass,
        sex_value,
        age,
        sibsp,
        parch,
        fare,
        embarked_value
    ]])

    if prediction[0] == 1:
        st.success("Passenger Survived")
    else:
        st.error("Passenger Did Not Survive")
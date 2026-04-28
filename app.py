import pandas as pd
import numpy as np
import streamlit as st

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# -------------------------------
# Custom Background Styling
# -------------------------------
# -------------------------------
# Animated Purple Background
# -------------------------------
def set_bg():
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(-45deg, #e0c3fc, #f5d0ff, #d9a7ff, #c2e9fb);
            background-size: 400% 400%;
            animation: gradientBG 10s ease infinite;
            color: #2d033b;
        }

        @keyframes gradientBG {
            0% {background-position: 0% 50%;}
            50% {background-position: 100% 50%;}
            100% {background-position: 0% 50%;}
        }

        /* Text area */
        textarea {
            background-color: #ffffff !important;
            color: #000000 !important;
            border-radius: 10px !important;
        }

        /* Button */
        div.stButton > button {
            background-color: #c77dff;
            color: white;
            border-radius: 10px;
            padding: 10px 20px;
            border: none;
        }

        div.stButton > button:hover {
            background-color: #9d4edd;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg()

# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("language.csv")  # keep CSV in same folder
    return df

df = load_data()

# -------------------------------
# Prepare Data
# -------------------------------
x = np.array(df["Text"])
y = np.array(df["language"])

cv = CountVectorizer()
X = cv.fit_transform(x)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.60, random_state=99
)

# -------------------------------
# Train Model
# -------------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🌍 Language Detection App")
st.write("Detect the language of any text using Machine Learning")

# Show dataset info
st.subheader("📊 Dataset Info")
st.write("Shape:", df.shape)
st.write("Languages:", df["language"].nunique())

# User input
user_input = st.text_area("✍️ Enter text:")

if st.button("Predict"):
    if user_input.strip() != "":
        data = cv.transform([user_input]).toarray()
        output = model.predict(data)

        st.success(f"🌐 Predicted Language: {output[0]}")
    else:
        st.warning("Please enter some text!")

# Show accuracy
st.subheader("📈 Model Performance")
st.write(f"Accuracy: {accuracy:.2f}")
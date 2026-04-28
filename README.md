# 🌍 Language Detection App

A Machine Learning web application that detects the language of input text using Natural Language Processing and a Naive Bayes model.

---
<img width="931" height="699" alt="image" src="https://github.com/user-attachments/assets/b5c11f38-c5f7-421e-90f7-ed1ba29d740f" />

## 🚀 Features

* 🌐 Detects language from user input text
* ⚡ Fast and lightweight ML model
* 📊 Displays dataset details and model accuracy
* 🎨 Interactive UI built with Streamlit

---

## 🛠️ Tech Stack

* Python
* Pandas & NumPy
* Scikit-learn
* Streamlit

---

## 📂 Project Structure

```
.
├── app.py              # Main Streamlit app
├── language.csv        # Dataset file
├── requirements.txt    # Dependencies
└── README.md           # Project documentation
```

---

## ▶️ Installation & Setup

### 1️⃣ Clone the Repository

```
git clone https://github.com/your-username/language-detection-app.git
cd language-detection-app
```

### 2️⃣ Install Dependencies

```
pip install -r requirements.txt
```

### 3️⃣ Run the Application

```
streamlit run app.py
```

---

## 📊 Model Information

* **Algorithm:** Multinomial Naive Bayes
* **Vectorizer:** CountVectorizer
* **Train-Test Split:** 60% Test Size
* **Accuracy:** Displayed in the app interface

---

## 💡 How It Works

1. Text data is converted into numerical format using CountVectorizer
2. Model is trained using Naive Bayes algorithm
3. User input is transformed and passed to the model
4. Predicted language is displayed instantly

---

## ✨ Future Enhancements

* 🔍 Support for more languages
* 🤖 Use advanced models (LSTM, Transformers)
* ☁️ Deploy on cloud platforms
* 🎨 Improve UI/UX design

---

## 🤝 Contributing

Contributions are welcome! Feel free to fork this repo and submit a pull request.

---

## ⭐ Support

If you like this project, don't forget to give it a **star ⭐** on GitHub!

---

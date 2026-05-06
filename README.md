# 📰 News Classification using Naive Bayes

## 📌 Overview

This is a **mini machine learning project** that demonstrates how to use the **Multinomial Naive Bayes algorithm** for text classification.

The model classifies news headlines into one of the following categories:

* 🌍 World
* 🏏 Sports
* 💼 Business
* 💻 Science & Technology

This project focuses on understanding the **core concepts of Naive Bayes + text vectorization**, rather than building a complex production system.

---

## 🎯 Objective

The goal of this project is to:

* Understand how **Naive Bayes works on text data**
* Learn **TF-IDF vectorization**
* Build a simple **end-to-end ML pipeline**
* Create a basic **interactive app using Streamlit**

---

## 🧠 Concepts Used

* Multinomial Naive Bayes
* Text preprocessing
* TF-IDF (Term Frequency - Inverse Document Frequency)
* N-grams (word combinations)
* Supervised Machine Learning

---

## 📂 Dataset

* **AG News Dataset**
* Contains news articles labeled into 4 categories:

  * 1 → World
  * 2 → Sports
  * 3 → Business
  * 4 → Sci/Tech

---

## ⚙️ How It Works

### 1. Data Preparation

* Title and description are combined into one text feature
* Labels are used as target classes

### 2. Feature Extraction

* Text is converted into numerical form using:

  * **TF-IDF Vectorizer**
  * **n-grams (1,3)**

### 3. Model Training

* Model used:

  * **Multinomial Naive Bayes**
* Trained on the dataset to learn word-category relationships

### 4. Prediction

* User inputs a news headline
* Text is transformed using the same vectorizer
* Model predicts the category

---

## 🚀 Running the Project

### 1. Install dependencies

```bash
pip install pandas scikit-learn streamlit
```

### 2. Run the app

```bash
streamlit run app.py
```

---

## 💡 Example

Input:

```
"New AI chip released by tech company"
```

Output:

```
Science & Tech
Confidence Probability: 0.82134
```

---

## 📊 Note

 - It always predicts the most probable class, even if confidence is low


## 🧠 Key Learning

> Machine Learning performance depends more on **data and features** than just the algorithm.

---

## 👤 Author

Built as a learning project to strengthen fundamentals in **Machine Learning and NLP**.

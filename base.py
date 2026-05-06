import pandas as pd 
from sklearn.naive_bayes import MultinomialNB
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

st.title("NEWS CLASSIFIER")

df = pd.read_csv(r'env\train.csv')

x= df.iloc[:, 1] + " " + df.iloc[:, 2]
y = df.iloc[:, 0]

dict1 = {1: 'World', 2: 'Sports', 3: 'Business', 4: 'Science & Tech'}

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.1, random_state=42)

model = MultinomialNB()
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,3))
x_train = vectorizer.fit_transform(x_train)
x_test = vectorizer.transform(x_test)

model.fit(x_train,y_train)
y_pred = model.predict(x_test)

news = st.text_input('Enter News Headline here')

if st.button('Classify'):
    prediction = model.predict(vectorizer.transform([news]))
    probab = model.predict_proba(vectorizer.transform([news]))
    st.write(dict1[prediction[0]])
    st.write(f' Confidence Probability: {max(probab[0])}')

if st.button('Show accuracy score of model'):
    st.write(f'Accuracy score:{accuracy_score(y_test, y_pred)}')

import streamlit as st
import pandas as pd
import pickle 
import os
from sklearn.feature_extraction.text import CountVectorizer , TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load files
df = pd.read_csv("cleaned_data.csv")
similarity = pickle.load(open("similarity.pkl", "rb"))

# Recommendation function
def recommend_course(course):
    index = df[df['course_title'] == course].index[0]

    distances = similarity[index]

    course_list = sorted(
        list(enumerate(distances)),
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    recommended = []

    for i in course_list:
        recommended.append(df.iloc[i[0]]['course_title'])

    return recommended


# Streamlit App
st.title("📚 Course Recommendation System")

st.write("Find similar courses based on your selected course")

course_name = st.selectbox(
    "Select Course",
    df['course_title'].values
)

if st.button("Recommend Courses"):

    recommendations = recommend_course(course_name)

    st.subheader("Recommended Courses:")

    for i, course in enumerate(recommendations, start=1):
        st.write(f"{i}. {course}")
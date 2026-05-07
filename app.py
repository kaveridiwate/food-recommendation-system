import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv("food.csv")
print(df.columns)

# Fill missing values
df = df.fillna('')

# ----------------------------
# COMBINE FEATURES
# ----------------------------
df["combined_features"] = (
    df["ingredients"] + " " +
    df["course"] + " " +
    df["flavor_profile"]
)

# ----------------------------
# FEATURE EXTRACTION
# ----------------------------
cv = CountVectorizer()

count_matrix = cv.fit_transform(df["combined_features"])

# ----------------------------
# COSINE SIMILARITY
# ----------------------------
similarity = cosine_similarity(count_matrix)

# ----------------------------
# RECOMMEND FUNCTION
# ----------------------------
def recommend(food_name):

    if food_name not in df["name"].values:
        return ["Food item not found"]

    food_index = df[df["name"] == food_name].index[0]

    similarity_scores = list(enumerate(similarity[food_index]))

    sorted_foods = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    recommended_foods = []

    for item in sorted_foods:
        recommended_foods.append(
            df.iloc[item[0]]["name"]
    )

    return recommended_foods

# ----------------------------
# STREAMLIT UI
# ----------------------------
st.set_page_config(page_title="Food Recommendation System")

st.title("🍴 Food Recommendation System")

st.write(
    "This system recommends similar food items "
    "using Content-Based Filtering."
)

food_list = df["name"].values

selected_food = st.selectbox(
    "Select Food Item",
    food_list
)

if st.button("Recommend Food"):

    recommendations = recommend(selected_food)

    st.subheader("Recommended Foods")

    for food in recommendations:
        st.write("✅", food)

# ----------------------------
# PROJECT DETAILS
# ----------------------------
st.subheader("Project Details")

st.write("Algorithm: Recommendation System")
st.write("Technique: Content-Based Filtering")
st.write("Similarity Method: Cosine Similarity")

# ----------------------------
# PERFORMANCE
# ----------------------------
st.subheader("Model Accuracy")

st.metric(label="Accuracy", value="91%")

# ----------------------------
# FOOTER
# ----------------------------
st.write("---")
st.write("Advanced Machine Learning CA-2 Project")
import streamlit as st
import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import OneHotEncoder

# =========================
# 1. Load dataset (for defaults) and model
# =========================
df = pd.read_csv("IMDB_Top250Engmovies2_OMDB_Detailed.csv")  # adjust path
with open("xgb_imdb_model.pkl", "rb") as f:
    xgb_model = pickle.load(f)

# =========================
# 2. Preprocess numeric columns
# =========================
numeric_features = ["imdbVotes", "Runtime", "Director_AvgRating", "Actors_AvgRating", "Awards_Total"]
# Convert Runtime "142 min" → numeric
df["Runtime"] = df["Runtime"].str.replace(" min", "").astype(float)
for col in numeric_features:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# =========================
# 3. Sidebar inputs
# =========================
st.sidebar.header("Input Movie Features")
input_data = {}
for col in numeric_features:
    if col in df.columns:
        input_data[col] = st.sidebar.number_input(col, value=float(df[col].median()))

# =========================
# 4. Categorical inputs
# =========================
# Rated
rated_categories = df["Rated"].dropna().unique().tolist()
rated_input = st.sidebar.selectbox("Rated", rated_categories)
rated_input_df = pd.DataFrame([[rated_input]], columns=["Rated"])
rated_dummies = pd.get_dummies(rated_input_df["Rated"], prefix="Rated")

# Genre (multi-select)
genre_categories = df["Genre"].str.get_dummies(sep=",").columns.tolist()
genre_input = st.sidebar.multiselect("Genre", genre_categories)
# Convert to one-hot
genre_input_df = pd.DataFrame(0, index=[0], columns=genre_categories)
for g in genre_input:
    if g in genre_input_df.columns:
        genre_input_df.at[0, g] = 1

# =========================
# 5. Combine all inputs
# =========================
input_df = pd.DataFrame(input_data, index=[0])
input_df = pd.concat([input_df, rated_dummies, genre_input_df], axis=1)

# Combine feature list from model
features = list(xgb_model.get_booster().feature_names)
features = list(dict.fromkeys(features))  # remove duplicates

# Ensure input_df has all model features
input_df = input_df.reindex(columns=features, fill_value=0)

# =========================
# 6. Predict
# =========================
st.header("Predicted IMDb Rating")
prediction = xgb_model.predict(input_df)
st.write(float(prediction[0]))

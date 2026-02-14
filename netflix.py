import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Netflix Content Performance Dashboard", layout="wide")

st.title("🎬 Netflix Content Performance & Viewer Retention Dashboard")

# ---------------------------------------------------
# 1. Generate Synthetic Dataset (1000 rows)
# ---------------------------------------------------

@st.cache_data
def generate_dataset(n=1000):
    np.random.seed(42)
    
    genres = ["Drama", "Comedy", "Action", "Thriller", "Romance", "Sci-Fi", "Horror"]
    content_type = ["Movie", "Series"]
    regions = ["North America", "Europe", "Asia", "South America"]
    
    data = {
        "Content_ID": [f"NF{1000+i}" for i in range(n)],
        "Title": [f"Show_{i}" for i in range(n)],
        "Genre": np.random.choice(genres, n),
        "Content_Type": np.random.choice(content_type, n),
        "Release_Year": np.random.randint(2000, 2024, n),
        "Watch_Time_Minutes": np.random.randint(30, 500, n),
        "Completion_Rate": np.random.uniform(40, 100, n),
        "Viewer_Rating": np.random.uniform(1, 5, n),
        "Region": np.random.choice(regions, n),
        "Subscribers": np.random.randint(1000, 100000, n)
    }
    
    df = pd.DataFrame(data)
    
    # Introduce missing values
    df.loc[np.random.choice(df.index, 20), "Viewer_Rating"] = np.nan
    df.loc[np.random.choice(df.index, 15), "Completion_Rate"] = np.nan
    
    return df

default_df = generate_dataset()

# ---------------------------------------------------
# 2. File Upload Option
# ---------------------------------------------------

uploaded_file = st.file_uploader("Upload Netflix Dataset (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = default_df.copy()

st.subheader("Raw Dataset")
st.dataframe(df.head())

# ---------------------------------------------------
# 3. Data Cleaning
# ---------------------------------------------------

st.subheader("Data Cleaning")

# Handle missing values
df["Viewer_Rating"].fillna(df["Viewer_Rating"].mean(), inplace=True)
df["Completion_Rate"].fillna(df["Completion_Rate"].median(), inplace=True)

# Standardize text
df["Genre"] = df["Genre"].str.title()
df["Content_Type"] = df["Content_Type"].str.title()

st.write("Missing values handled & text standardized.")

# ---------------------------------------------------
# 4. Feature Engineering
# ---------------------------------------------------

st.subheader("Feature Engineering")

# Engagement Score
df["Engagement_Score"] = (
    df["Watch_Time_Minutes"] * 0.4 +
    df["Completion_Rate"] * 0.4 +
    df["Viewer_Rating"] * 20 * 0.2
)

# Popularity Index
df["Popularity_Index"] = df["Subscribers"] * df["Viewer_Rating"]

# Retention Category
df["Retention_Category"] = np.where(df["Completion_Rate"] > 75, "High", "Low")

st.write("New features created: Engagement Score, Popularity Index, Retention Category")

# ---------------------------------------------------
# 5. Regex Extraction
# ---------------------------------------------------

st.subheader("Regex Feature Extraction")

# Extract numeric part from Content_ID
df["Content_Number"] = df["Content_ID"].apply(
    lambda x: re.findall(r'\d+', x)[0]
)

st.write("Extracted numeric Content Number using Regex.")

# ---------------------------------------------------
# 6. Normalization
# ---------------------------------------------------

st.subheader("Normalization")

scaler = MinMaxScaler()

numerical_cols = ["Watch_Time_Minutes", "Completion_Rate", 
                  "Viewer_Rating", "Subscribers", 
                  "Engagement_Score", "Popularity_Index"]

df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

st.write("Numerical columns normalized using MinMaxScaler.")

# ---------------------------------------------------
# 7. Dashboard Visualizations
# ---------------------------------------------------

st.subheader("Dashboard Insights")

col1, col2 = st.columns(2)

with col1:
    st.write("### Genre vs Average Engagement")
    genre_engagement = df.groupby("Genre")["Engagement_Score"].mean()
    fig, ax = plt.subplots()
    genre_engagement.plot(kind='bar', ax=ax)
    st.pyplot(fig)

with col2:
    st.write("### Completion Rate Distribution")
    fig2, ax2 = plt.subplots()
    sns.histplot(df["Completion_Rate"], bins=20, ax=ax2)
    st.pyplot(fig2)

st.write("### Top 10 Most Popular Content")
top10 = df.sort_values("Popularity_Index", ascending=False).head(10)
st.dataframe(top10)

# ---------------------------------------------------
# 8. KPIs
# ---------------------------------------------------

st.subheader("Key Metrics")

col3, col4, col5 = st.columns(3)

col3.metric("Average Engagement", round(df["Engagement_Score"].mean(), 2))
col4.metric("Average Completion Rate", round(df["Completion_Rate"].mean(), 2))
col5.metric("Average Viewer Rating", round(df["Viewer_Rating"].mean(), 2))

st.success("Dashboard Ready for Deployment 🚀")

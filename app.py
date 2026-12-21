import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer

# Page Configuration
st.set_page_config(
    page_title="CareerGuide AI",
    page_icon="🎓",
    layout="wide"
)

# Load Dataset
@st.cache_data
def load_data():
    return pd.read_csv("careers.csv")

df = load_data()

# Main Heading
st.title("🎓 CareerGuide AI")
st.subheader("AI-Based Career Recommendation System")

st.write(
    "Discover suitable career paths based on your "
    "education, skills, and interests."
)

st.divider()

# Student Profile
st.header("👤 Student Profile")

name = st.text_input("Enter Your Name")

education = st.selectbox(
    "Select Your Education",
    [
        "12th", "Diploma", "BCA", "B.Tech",
        "B.Sc", "BBA", "MCA", "M.Tech",
        "B.Com", "MBA", "M.Sc", "Other"
    ]
)

skills = st.multiselect(
    "Select Your Skills",
    [
        "Python", "Java", "C++", "SQL",
        "Machine Learning", "Data Analysis",
        "Communication", "Problem Solving",
        "Web Development", "Statistics"
    ]
)

interests = st.multiselect(
    "Select Your Interests",
    [
        "Data", "Artificial Intelligence",
        "Software Development", "Business",
        "Design", "Research"
    ]
)

# Learning Suggestions
learning_suggestions = {
    "Python": "Practice Python programming and build projects.",
    "SQL": "Learn SQL queries and database management.",
    "Machine Learning": "Study ML algorithms and build projects.",
    "Statistics": "Learn probability and statistical analysis.",
    "Java": "Practice Java and object-oriented programming.",
    "C++": "Learn C++ fundamentals and data structures.",
    "Data Analysis": "Practice data cleaning and visualization.",
    "Web Development": "Learn HTML, CSS and JavaScript.",
    "Problem Solving": "Practice coding problems regularly.",
    "Communication": "Improve presentation and communication skills."
}

# Recommendation Button
if st.button("Find My Career"):

    if not name or not skills or not interests:

        st.warning(
            "Please enter your name and select your skills and interests."
        )

    else:

        # Student Profile
        student_profile = " ".join(skills + interests)

        # Career Profiles
        career_profiles = (
            df["Skills"].fillna("").astype(str)
            + " "
            + df["Interests"].fillna("").astype(str)
        ).tolist()

        # TF-IDF Model
        vectorizer = TfidfVectorizer()

        tfidf_matrix = vectorizer.fit_transform(
            career_profiles + [student_profile]
        )

        # Text Similarity
        student_vector = tfidf_matrix[-1]
        career_vectors = tfidf_matrix[:-1]

        similarity_scores = (
            student_vector @ career_vectors.T
        ).toarray().flatten()

        # Education Matching
        education_scores = []

        for _, row in df.iterrows():

            suitable_education = str(
                row["Suitable Education"]
            ).split("|")

            suitable_education = [
                item.strip() for item in suitable_education
            ]

            if education == "Other":
                education_score = 0.5
            elif education in suitable_education:
                education_score = 1.0
            else:
                education_score = 0.0

            education_scores.append(education_score)

        # Combined Recommendation Score
        results = df.copy()

        results["Skill Interest Score"] = similarity_scores * 100

        results["Education Score"] = (
            pd.Series(education_scores) * 100
        )

        results["Match Score"] = (
            0.60 * results["Skill Interest Score"]
            + 0.40 * results["Education Score"]
        ).round(2)

        results = results.sort_values(
            by="Match Score",
            ascending=False
        ).reset_index(drop=True)

        # Welcome Message
        st.success(f"Welcome, {name}!")

        st.divider()

        # Dashboard
        st.header("📊 Career Recommendation Dashboard")

        top_career = results.iloc[0]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Top Career", top_career["Career"])

        with col2:
            st.metric(
                "Best Match Score",
                f"{top_career['Match Score']}%"
            )

        with col3:
            st.metric("Selected Skills", len(skills))

        st.divider()

        # Top 3 Careers
        st.header("🏆 Top 3 Career Recommendations")

        for _, row in results.head(3).iterrows():

            st.subheader(row["Career"])

            score = float(row["Match Score"])

            st.progress(score / 100)

            st.write(f"Match Score: {score}%")

            st.write(row["Description"])

            st.write(f"Required Skills: {row['Skills']}")

            st.write(
                f"Suitable Education: {row['Suitable Education']}"
            )

            st.divider()

        # Career Comparison Chart
        st.header("📈 Career Match Comparison")

        fig = px.bar(
            results,
            x="Career",
            y="Match Score",
            title="Career Compatibility Scores",
            text="Match Score"
        )

        fig.update_layout(
            yaxis_title="Match Score (%)",
            xaxis_title="Career",
            yaxis_range=[0, 100]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

        # Skill Gap Analysis
        st.header("🎯 Skill Gap Analysis")

        selected_career = st.selectbox(
            "Select a Career to Analyze",
            results["Career"].tolist()
        )

        career_data = results[
            results["Career"] == selected_career
        ].iloc[0]

        required_skills = [
            skill.strip()
            for skill in str(career_data["Skills"]).split(",")
        ]

        matched_skills = [
            skill for skill in required_skills
            if skill in skills
        ]

        missing_skills = [
            skill for skill in required_skills
            if skill not in skills
        ]

        st.write("**Your Existing Skills:**")

        if matched_skills:
            st.success(", ".join(matched_skills))
        else:
            st.info("No matching skills found.")

        st.write("**Skills You Need to Learn:**")

        if missing_skills:

            for skill in missing_skills:

                st.warning(skill)

                suggestion = learning_suggestions.get(
                    skill,
                    f"Explore beginner courses and practice {skill}."
                )

                st.write(f"Learning Suggestion: {suggestion}")

        else:

            st.success("You already have all the listed skills!")

        st.divider()

        # All Recommendations
        st.header("📋 All Career Recommendations")

        st.dataframe(
            results[
                [
                    "Career",
                    "Match Score",
                    "Skill Interest Score",
                    "Education Score",
                    "Description"
                ]
            ],
            use_container_width=True
        )

        st.caption(
            "Note: Recommendations use TF-IDF text similarity "
            "(60%) and education matching (40%). "
            "These scores are indicative, not guaranteed predictions "
            "of career success."
        )
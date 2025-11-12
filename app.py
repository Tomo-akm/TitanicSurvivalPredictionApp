import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from model import TitanicModel

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide"
)

# Title and description
st.title("🚢 Titanic Survival Prediction App")
st.markdown("""
This app predicts the survival probability of Titanic passengers using a Random Forest machine learning model.
Adjust the parameters on the left sidebar to see predictions!
""")

# Initialize or load model
@st.cache_resource
def load_model():
    model = TitanicModel()
    train_score, test_score = model.train(n_estimators=100, max_depth=10, random_state=42)
    return model, train_score, test_score

# Load model
with st.spinner("Loading model..."):
    titanic_model, train_score, test_score = load_model()

# Display model performance
st.sidebar.header("📊 Model Performance")
st.sidebar.metric("Training Accuracy", f"{train_score:.2%}")
st.sidebar.metric("Test Accuracy", f"{test_score:.2%}")
st.sidebar.markdown("---")

# Sidebar for passenger parameters
st.sidebar.header("👤 Passenger Parameters")

# Passenger class
pclass = st.sidebar.selectbox(
    "Passenger Class",
    options=[1, 2, 3],
    index=2,
    help="1 = First Class, 2 = Second Class, 3 = Third Class"
)

# Sex
sex = st.sidebar.selectbox(
    "Sex",
    options=['male', 'female'],
    index=0
)

# Age
age = st.sidebar.slider(
    "Age",
    min_value=0.0,
    max_value=80.0,
    value=30.0,
    step=1.0
)

# Number of siblings/spouses
sibsp = st.sidebar.number_input(
    "Number of Siblings/Spouses Aboard",
    min_value=0,
    max_value=8,
    value=0
)

# Number of parents/children
parch = st.sidebar.number_input(
    "Number of Parents/Children Aboard",
    min_value=0,
    max_value=6,
    value=0
)

# Fare
fare = st.sidebar.slider(
    "Fare (in British Pounds)",
    min_value=0.0,
    max_value=500.0,
    value=32.0,
    step=1.0
)

# Port of embarkation
embarked = st.sidebar.selectbox(
    "Port of Embarkation",
    options=['C', 'Q', 'S'],
    index=2,
    help="C = Cherbourg, Q = Queenstown, S = Southampton"
)

# Predict button
if st.sidebar.button("🔮 Predict Survival", type="primary"):
    # Make prediction
    prediction, probability = titanic_model.predict(
        pclass=pclass,
        sex=sex,
        age=age,
        sibsp=sibsp,
        parch=parch,
        fare=fare,
        embarked=embarked
    )

    # Display results
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Prediction Result")
        if prediction == 1:
            st.success("✅ **SURVIVED**")
            st.markdown(f"### Survival Probability: {probability[1]:.2%}")
        else:
            st.error("❌ **DID NOT SURVIVE**")
            st.markdown(f"### Survival Probability: {probability[1]:.2%}")

        # Display probability breakdown
        st.markdown("---")
        st.markdown("### Probability Breakdown")
        prob_df = pd.DataFrame({
            'Outcome': ['Did Not Survive', 'Survived'],
            'Probability': [probability[0], probability[1]]
        })

        # Create probability bar chart
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = ['#ff6b6b', '#51cf66']
        bars = ax.barh(prob_df['Outcome'], prob_df['Probability'], color=colors)
        ax.set_xlabel('Probability')
        ax.set_xlim(0, 1)

        # Add percentage labels on bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2,
                   f'{prob_df["Probability"].iloc[i]:.1%}',
                   ha='left', va='center', fontweight='bold', fontsize=12)

        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("Passenger Summary")
        summary_data = {
            "Parameter": [
                "Passenger Class",
                "Sex",
                "Age",
                "Siblings/Spouses",
                "Parents/Children",
                "Fare",
                "Port of Embarkation"
            ],
            "Value": [
                f"{pclass} ({'First' if pclass == 1 else 'Second' if pclass == 2 else 'Third'} Class)",
                sex.capitalize(),
                f"{age} years",
                sibsp,
                parch,
                f"£{fare:.2f}",
                f"{embarked} ({'Cherbourg' if embarked == 'C' else 'Queenstown' if embarked == 'Q' else 'Southampton'})"
            ]
        }
        st.table(pd.DataFrame(summary_data))

        # Feature importance
        st.markdown("---")
        st.subheader("Feature Importance")
        importance_df = titanic_model.get_feature_importance()

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis', ax=ax2)
        ax2.set_xlabel('Importance')
        ax2.set_ylabel('Feature')
        plt.tight_layout()
        st.pyplot(fig2)

else:
    st.info("👈 Adjust the passenger parameters in the sidebar and click 'Predict Survival' to see the prediction!")

# Additional information
st.markdown("---")
st.markdown("""
### About the Titanic Dataset
The sinking of the Titanic is one of the most infamous shipwrecks in history. On April 15, 1912, during her maiden voyage,
the widely considered "unsinkable" RMS Titanic sank after colliding with an iceberg. Unfortunately, there weren't enough
lifeboats for everyone onboard, resulting in the death of 1502 out of 2224 passengers and crew.

While there was some element of luck involved in surviving, it seems some groups of people were more likely to survive than others.

This model uses features like passenger class, sex, age, family relationships, fare, and port of embarkation to predict
survival probability.
""")

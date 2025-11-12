import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import seaborn as sns

class TitanicModel:
    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.feature_names = []

    def load_and_prepare_data(self):
        """Load Titanic dataset and prepare it for training"""
        # Load Titanic dataset from seaborn
        df = sns.load_dataset('titanic')

        # Select relevant features
        features = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
        target = 'survived'

        # Remove rows with missing target
        df = df.dropna(subset=[target])

        # Fill missing values
        df['age'].fillna(df['age'].median(), inplace=True)
        df['fare'].fillna(df['fare'].median(), inplace=True)
        df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)

        # Prepare features and target
        X = df[features].copy()
        y = df[target]

        # Encode categorical variables
        for col in ['sex', 'embarked']:
            self.label_encoders[col] = LabelEncoder()
            X[col] = self.label_encoders[col].fit_transform(X[col])

        self.feature_names = features

        return X, y

    def train(self, n_estimators=100, max_depth=10, random_state=42):
        """Train the Random Forest model"""
        X, y = self.load_and_prepare_data()

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_state
        )

        # Train Random Forest
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )
        self.model.fit(X_train, y_train)

        # Calculate accuracy
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)

        return train_score, test_score

    def predict(self, pclass, sex, age, sibsp, parch, fare, embarked):
        """Predict survival probability for a passenger"""
        # Encode categorical variables
        sex_encoded = self.label_encoders['sex'].transform([sex])[0]
        embarked_encoded = self.label_encoders['embarked'].transform([embarked])[0]

        # Create feature array
        features = np.array([[pclass, sex_encoded, age, sibsp, parch, fare, embarked_encoded]])

        # Predict probability
        probability = self.model.predict_proba(features)[0]
        prediction = self.model.predict(features)[0]

        return prediction, probability

    def get_feature_importance(self):
        """Get feature importance from the trained model"""
        if self.model is None:
            return None

        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        return importance_df

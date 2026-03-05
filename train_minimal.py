import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

# Load Data
df = pd.read_csv('placement.csv')
df = df[df['placed'] == 1]
df = df.drop(columns=['student_id', 'placed'])

# Minimal Sample
df = df.sample(1000, random_state=42)

# Features and Target
X = df.drop(columns=['salary_lpa'])
y = df['salary_lpa']

# Preprocessing
numeric_features = X.select_dtypes(exclude=['object']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
categorical_transformer = Pipeline(steps=[('encoder', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# Full Pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42))
])

# Train
print("Training minimal model...")
model_pipeline.fit(X, y)

# Save
with open('model_pipeline.pkl', 'wb') as f:
    pickle.dump(model_pipeline, f)

print("Minimal model saved as model_pipeline.pkl")

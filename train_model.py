import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load Data
df = pd.read_csv('placement.csv')

# 2. Preprocessing
# We only care about students who were placed
df = df[df['placed'] == 1]
df = df.drop(columns=['student_id', 'placed'])

# Sample data for speed if it's very large
if len(df) > 20000:
    df = df.sample(20000, random_state=42)

# Features and Target
X = df.drop(columns=['salary_lpa'])
y = df['salary_lpa']

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(exclude=['object']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

# 3. Create Preprocessing Pipeline
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# 4. Define the Full Pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42))
])

# 5. Hyperparameter Tuning (Simplified for speed)
param_grid = {
    'regressor__n_estimators': [50, 100],
    'regressor__max_depth': [10, 20]
}

print("Starting Hyperparameter Tuning (Grid Search)...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

grid_search = GridSearchCV(model_pipeline, param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV R2 Score: {grid_search.best_score_:.4f}")

# 6. Evaluate
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"Test R2 Score: {r2:.4f}")
print(f"Test MAE: {mae:.4f}")

# 7. Save Model
with open('model_pipeline.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print("Model saved as model_pipeline.pkl")

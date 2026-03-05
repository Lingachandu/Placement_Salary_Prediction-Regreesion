# Placement Salary Prediction System

This project uses a Random Forest Regression model to predict student placement salaries based on academic performance, technical skills, and experience.

## ✨ Features
- **ML Pipeline**: Automated scaling and encoding using Scikit-Learn.
- **Smart Tuning**: Hyperparameter optimization with GridSearchCV.
- **Web UI**: Professional dashboard built with Streamlit.
- **API**: Modern REST API built with FastAPI and Pydantic validation.

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install pandas scikit-learn streamlit fastapi uvicorn seaborn matplotlib
```

### 2. Training the Model
Generate the model artifact (`model_pipeline.pkl`) by running:
```bash
python train_model.py
```

### 3. Launch the Streamlit Web App
```bash
streamlit run app.py
```

### 4. Launch the FastAPI Server
```bash
uvicorn fast_api:app --reload
```

## 🛠️ Project Structure
- `placement.csv`: The primary dataset.
- `train_model.py`: Complete training pipeline with grid search.
- `app.py`: Streamlit application code.
- `fast_api.py`: FastAPI server code.
- `eda.py`: Preliminary data exploration script.
- `model_pipeline.pkl`: The saved model (after training).

---
*Created with ❤️ for Placement Salary Prediction.*

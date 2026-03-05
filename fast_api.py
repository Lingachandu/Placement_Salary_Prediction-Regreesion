from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import pickle
import numpy as np

app = FastAPI(title="Placement Salary Prediction API")

# Define Data Model for Input Validation
class StudentData(BaseModel):
    gender: str
    age: int
    city_tier: str
    ssc_percentage: float
    ssc_board: str
    hsc_percentage: float
    hsc_board: str
    hsc_stream: str
    degree_percentage: float
    degree_field: str
    mba_percentage: float
    specialization: str
    internships_count: int
    projects_count: int
    certifications_count: int
    technical_skills_score: float
    soft_skills_score: float
    aptitude_score: float
    communication_score: float
    work_experience_months: int
    leadership_roles: int
    extracurricular_activities: int
    backlogs: int

# Load the model
try:
    with open('model_pipeline.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    model = None

@app.post("/predict")
async def predict(data: StudentData):
    if model is None:
        raise HTTPException(status_code=500, detail="Model file not found. Please train the model first.")
    
    try:
        # Convert Pydantic object to dict and then DataFrame
        input_data = pd.DataFrame([data.dict()])
        
        # Predict
        prediction = model.predict(input_data)[0]
        
        return {
            "predicted_salary_lpa": float(prediction),
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

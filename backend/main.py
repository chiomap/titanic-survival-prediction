# import the dependencies

from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path
import joblib
import pandas as pd

# locate and load trained pipeline
model = joblib.load('./models/titanic_model_pipeline.pkl')

# create the fastApi model
app = FastAPI(
    title='Titanic Survival Prediction API',
    description = 'An API that predicts Titanic Passenger Survival',
    version ='1.0'
)

# define the expected passenger information
class Passenger(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: str
    Age: float | None = Field(default=None, ge=0, le=100)
    SibSp: int =  Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0)
    Cabin: str | None  = None
    Embarked: str | None = None


#API homepage/Health check
@app.get('/')
def home():
    return {
        'message': 'Titanic Survival Prediction API is up and running'
        
    }

#prediction endpoint
@app.post('/predict')
def predict_survival(passenger: Passenger):
    passenger_data = pd.DataFrame([passenger.model_dump()])
    
    if passenger_data['Cabin'].isna().all():
        passenger_data = passenger_data.drop(columns=['Cabin'])
    
    # FIXED - handle DataFrame return
    pred = model.predict(passenger_data)
    # Convert to simple number
    if hasattr(pred, 'iloc'):
        prediction = int(pred.iloc[0, 0]) if len(pred.columns) > 0 else int(pred.iloc[0])
    else:
        prediction = int(pred[0])
    
    # For probability
    try:
        proba = model.predict_proba(passenger_data)
        if hasattr(proba, 'iloc'):
            proba_value = float(proba.iloc[0, 1])
        else:
            proba_value = float(proba[0][1])
    except:
        proba_value = 0
    
    result = 'Survived' if prediction == 1 else 'Did not survive'
    
    return {
        'prediction': prediction,
        'result': result,
        'probability': round(proba_value * 100, 2)
    
    }
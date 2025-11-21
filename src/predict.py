# src/predict.py
import pandas as pd
import joblib

def predict_student(student_data):
    # Load trained models
    enroll_model = joblib.load("model/enrollment_model.pkl")
    grad_model   = joblib.load("model/graduation_model.pkl")
    
    # Convert input to DataFrame
    df = pd.DataFrame([student_data])
    
    # Predict enrollment
    enroll_pred = enroll_model.predict(df)[0]
    enroll_prob = enroll_model.predict_proba(df)[0][enroll_pred]
    
    # Predict graduation
    grad_pred = grad_model.predict(df)[0]
    grad_prob = grad_model.predict_proba(df)[0][grad_pred]
    
    return enroll_pred, enroll_prob, grad_pred, grad_prob

if __name__ == "__main__":
    # Sample student data
    sample_student = {
    "gpa": 3.0,
    "attendance_pct": 85,
    "age": 19,
    "gender": 1,
    "program_interest": 0,
    "prev_applications": 0,
    "financial_aid": 1,
    "engaged_with_support": 1
}


    enroll_pred, enroll_prob, grad_pred, grad_prob = predict_student(sample_student)
    
    # Student-friendly output
    print("\n=== STUDENT SUCCESS PREDICTION ===")
    print(f"Enrollment Likelihood: {'YES' if enroll_pred==1 else 'NO'} ({enroll_prob*100:.1f}%)")
    print(f"Graduation Likelihood: {'YES' if grad_pred==1 else 'NO'} ({grad_prob*100:.1f}%)")

import pandas as pd
import joblib

# Load trained models
enroll_model = joblib.load("model/enrollment_model.pkl")
grad_model   = joblib.load("model/graduation_model.pkl")

def predict_student_batch(df_input):
    # Map student-friendly columns to model features
    df = pd.DataFrame({
        "gpa": df_input["grade_avg"],
        "attendance_pct": df_input["attendance"],
        "age": df_input["age"],
        "gender": df_input["gender"],
        "program_interest": 0,
        "prev_applications": 0,
        "financial_aid": 0,
        "engaged_with_support": 0
    })

    # Predictions
    enroll_pred = enroll_model.predict(df)
    enroll_prob = enroll_model.predict_proba(df).max(axis=1)

    grad_pred = grad_model.predict(df)
    grad_prob = grad_model.predict_proba(df).max(axis=1)

    # Recommendations
    enroll_rec = ["Likely to enroll – standard onboarding" if p>=0.5 else "Low enrollment likelihood – follow up with outreach" for p in enroll_prob]
    grad_rec   = ["Low risk – no action needed" if p>=0.7 else "Moderate risk – monitor progress" if p>=0.5 else "High risk – assign mentoring/counseling" for p in grad_prob]

    # Build results DataFrame
    results = pd.DataFrame({
        "Gender": df_input["gender"],
        "Age": df_input["age"],
        "Enrollment Prediction": ["YES" if p==1 else "NO" for p in enroll_pred],
        "Enrollment Probability": enroll_prob.round(2)*100,
        "Enrollment Recommendation": enroll_rec,
        "Graduation Prediction": ["YES" if p==1 else "NO" for p in grad_pred],
        "Graduation Probability": grad_prob.round(2)*100,
        "Graduation Recommendation": grad_rec
    })

    return results

# =======================
# CLI interface
# =======================
def main():
    print("=== BATCH STUDENT SUCCESS PREDICTOR ===")
    csv_path = input("Enter CSV file path (e.g., data/student_data.csv): ")

    try:
        df_input = pd.read_csv(csv_path)
    except FileNotFoundError:
        print("CSV file not found. Please check the path.")
        return

    results = predict_student_batch(df_input)
    print("\n=== RESULTS ===")
    print(results.to_string(index=False))

    # Optional: save results
    save = input("\nDo you want to save the results to CSV? (y/n): ").lower()
    if save == "y":
        output_path = "data/student_predictions.csv"
        results.to_csv(output_path, index=False)
        print(f"Results saved to {output_path}")

if __name__ == "__main__":
    main()

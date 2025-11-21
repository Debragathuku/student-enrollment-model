def main():
    print("=== STUDENT SUCCESS PREDICTOR ===")
    print("Enter your details:\n")

    gender = int(input("Gender (0=Male, 1=Female): "))
    age = int(input("Age: "))
    grade_avg = float(input("Average Grade (0-100): "))
    attendance = float(input("Attendance (%) : "))

    student_data = {
        "gender": gender,
        "age": age,
        "grade_avg": grade_avg,
        "attendance": attendance
    }

    enroll_pred, enroll_prob, grad_pred, grad_prob = predict_student(student_data)

    # Determine recommendations
    if grad_prob < 0.5:
        grad_recommendation = "High risk – assign mentoring/counseling"
    elif grad_prob < 0.7:
        grad_recommendation = "Moderate risk – monitor progress"
    else:
        grad_recommendation = "Low risk – no action needed"

    if enroll_prob < 0.5:
        enroll_recommendation = "Low enrollment likelihood – follow up with outreach"
    else:
        enroll_recommendation = "Likely to enroll – standard onboarding"

    # Display results as a simple table
    print("\n=== RESULTS ===")
    print(f"{'Metric':<25}{'Prediction':<10}{'Probability':<12}{'Recommendation'}")
    print(f"{'-'*70}")
    print(f"{'Enrollment':<25}{'YES' if enroll_pred==1 else 'NO':<10}{enroll_prob*100:.1f}%     {enroll_recommendation}")
    print(f"{'Graduation':<25}{'YES' if grad_pred==1 else 'NO':<10}{grad_prob*100:.1f}%     {grad_recommendation}")

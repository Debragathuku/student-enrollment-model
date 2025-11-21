import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from preprocess import prepare_data

def train_model(target, save_path):
    df = prepare_data()

    X = df.drop(columns=["enrolled", "graduated"])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    joblib.dump(model, save_path)
    print(f"{target} model saved to {save_path}")

def main():
    train_model("enrolled", "model/enrollment_model.pkl")
    train_model("graduated", "model/graduation_model.pkl")

if __name__ == "__main__":
    main()

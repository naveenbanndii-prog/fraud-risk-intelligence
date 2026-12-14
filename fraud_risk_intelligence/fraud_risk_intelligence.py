"""
Fraud Risk Intelligence (basic version)
Combines a machine learning model with simple business rules.
Install: pip install pandas numpy scikit-learn
Run:     python fraud_risk_intelligence.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURES = ["amount", "hour", "new_device", "foreign", "txns_last_hour"]


# 1. Data (synthetic; replace with your own CSV if you have one)
def make_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "amount": rng.exponential(3000, n).round(2),
        "hour": rng.integers(0, 24, n),
        "new_device": rng.binomial(1, 0.10, n),
        "foreign": rng.binomial(1, 0.08, n),
        "txns_last_hour": rng.poisson(1.2, n),
    })
    logit = (-5.0
             + 2.0 * (df.amount > 8000)
             + 1.2 * (df.hour < 5)
             + 1.8 * df.new_device
             + 1.6 * df.foreign
             + 1.5 * (df.txns_last_hour >= 4))
    df["is_fraud"] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return df


# 2. Model
def train_model(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["is_fraud"], test_size=0.25,
        stratify=df["is_fraud"], random_state=42)
    model = RandomForestClassifier(
        n_estimators=200, max_depth=6,
        class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)

    print("=== Model Performance ===")
    print(classification_report(y_test, model.predict(X_test), digits=3))
    print("ROC-AUC:", round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 3))
    return model


# 3. Rules that explain the risk
def rule_reasons(t):
    checks = [
        (t["amount"] > 8000, "High amount"),
        (t["hour"] < 5, "Late-night transaction"),
        (t["new_device"] == 1, "New device"),
        (t["foreign"] == 1, "Foreign location"),
        (t["txns_last_hour"] >= 4, "Many transactions in one hour"),
    ]
    return [reason for hit, reason in checks if hit]


# 4. Risk intelligence: score, level, action, reasons
def assess(model, t):
    ml_prob = model.predict_proba(pd.DataFrame([t])[FEATURES])[0, 1]
    reasons = rule_reasons(t)
    score = round(100 * (0.7 * ml_prob + 0.3 * len(reasons) / 5))

    if score >= 65:
        level, action = "HIGH", "Block and investigate"
    elif score >= 35:
        level, action = "MEDIUM", "Verify with OTP"
    else:
        level, action = "LOW", "Approve"

    return {"score": score, "level": level, "action": action,
            "reasons": reasons or ["No rule triggered"]}


def show(result):
    print(f"Risk Score : {result['score']}/100")
    print(f"Risk Level : {result['level']}")
    print(f"Action     : {result['action']}")
    print(f"Reasons    : {', '.join(result['reasons'])}")


def ask(prompt, cast, low, high):
    while True:
        try:
            value = cast(input(prompt))
            if low <= value <= high:
                return value
        except ValueError:
            pass
        print(f"Enter a number from {low} to {high}.")


def main():
    model = train_model(make_data())

    samples = {
        "Normal purchase": dict(amount=1200, hour=14, new_device=0, foreign=0, txns_last_hour=1),
        "Suspicious": dict(amount=25000, hour=2, new_device=1, foreign=1, txns_last_hour=6),
    }
    for name, t in samples.items():
        print(f"\n--- {name} ---")
        show(assess(model, t))

    while input("\nCheck your own transaction? (y/n): ").strip().lower() == "y":
        t = {
            "amount": ask("Amount: ", float, 0, 1e9),
            "hour": ask("Hour (0-23): ", int, 0, 23),
            "new_device": ask("New device? (1=yes, 0=no): ", int, 0, 1),
            "foreign": ask("Foreign location? (1=yes, 0=no): ", int, 0, 1),
            "txns_last_hour": ask("Transactions in last hour: ", int, 0, 1000),
        }
        show(assess(model, t))


if __name__ == "__main__":
    main()

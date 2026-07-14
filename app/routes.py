# app/routes.py
from flask import render_template, request, redirect, url_for, session, current_app
from app import app
import pandas as pd
from app.utils import is_compatible
import numpy as np
import os
import pickle
from datetime import datetime

# ------------------ CONSTANTS ------------------
VALID_BLOOD = {"A+","A-","B+","B-","AB+","AB-","O+" ,"O-"}

app.secret_key = "supersecretkey"

DATASET_DIR = "datasets"
DONOR_CSV = os.path.join(DATASET_DIR, "synthetic_donors.csv")

MODEL_PATH = os.path.join("ml", "availability_model.pkl")
SCALER_PATH = os.path.join("ml", "scaler.pkl")

# ------------------ LOAD AI MODEL ------------------
availability_model = None
scaler = None

try:
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        with open(MODEL_PATH, "rb") as f:
            availability_model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        print("✅ AI model loaded")
    else:
        print("⚠️ AI model not found, running rule-based fallback")
except Exception as e:
    print("⚠️ Model load failed:", e)

# ------------------ HOME ------------------
@app.route("/")
def index():
    return render_template("index.html")

# ------------------ DONOR REGISTRATION ------------------
@app.route("/donor", methods=["GET", "POST"])
def donor():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        age_raw = request.form.get("age", "").strip()
        blood_type = request.form.get("blood_type", "").strip().upper()
        city = request.form.get("city", "").strip()
        contact = request.form.get("contact", "").strip()
        last_date = request.form.get("last_date", "").strip()

        if blood_type not in VALID_BLOOD:
            return render_template("donor.html", error="Invalid blood group")

        try:
            age = int(age_raw)
        except:
            return render_template("donor.html", error="Age must be numeric")

        os.makedirs(DATASET_DIR, exist_ok=True)

        if not os.path.exists(DONOR_CSV):
            pd.DataFrame(columns=[
                "Donor_ID","Name","Age","Blood_Type",
                "City","Last_Donation_Date","Contact"
            ]).to_csv(DONOR_CSV, index=False)

        try:
            donor_df = pd.read_csv(DONOR_CSV)
            donor_id = f"D{len(donor_df)+1:03d}"

            donor_df.loc[len(donor_df)] = [
                donor_id, name, age, blood_type,
                city, last_date, contact
            ]

            # ✅ SAFE WRITE (NO TEMP FILE)
            donor_df.to_csv(DONOR_CSV, index=False)

        except Exception as e:
            current_app.logger.exception(e)
            return render_template("success.html", message=f"Error saving donor: {e}")

        return render_template("success.html", message="Donor Registered Successfully")

    return render_template("donor.html")

# ------------------ RECIPIENT SEARCH ------------------
@app.route("/recipient", methods=["GET", "POST"])
def recipient():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        blood_req = request.form.get("blood_type", "").strip().upper()
        city = request.form.get("city", "").strip()

        if blood_req not in VALID_BLOOD:
            return render_template("recipient.html", error="Invalid blood group")

        if not os.path.exists(DONOR_CSV):
            return render_template("recipient.html", error="No donors available")

        donor_df = pd.read_csv(DONOR_CSV)
        donor_df["Blood_Type"] = donor_df["Blood_Type"].str.upper().str.strip()

        # -------- Availability Prediction --------
        def days_since(date_str):
            try:
                d = datetime.strptime(date_str, "%Y-%m-%d")
                return (datetime.now() - d).days
            except:
                return None

        def predict(row):
            days = days_since(row["Last_Donation_Date"])
            if availability_model and scaler:
                X = np.array([[row["Age"], days if days else 365]])
                try:
                    pred = availability_model.predict(scaler.transform(X))[0]
                    return "Likely Available" if pred == 1 else "Not Available"
                except:
                    pass
            return "Likely Available" if days and days > 90 else "Not Available"

        donor_df["Predicted_Availability"] = donor_df.apply(predict, axis=1)

        donor_df["Score"] = donor_df.apply(lambda r: (
            (3 if is_compatible(r["Blood_Type"], blood_req) else 0) +
            (2 if r["City"].lower() == city.lower() else 0) +
            (1 if r["Age"] < 40 else 0)
        ), axis=1)

        matched = donor_df[donor_df["Score"] > 0].sort_values("Score", ascending=False)

        return render_template("results.html", recipient=name,
                               donors=matched.to_dict(orient="records"))

    return render_template("recipient.html")

# ------------------ LOGIN ------------------
@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        users = pd.read_csv("datasets/users.csv")
        user = users[(users["Username"]==request.form["username"]) &
                     (users["Password"]==request.form["password"])]
        if not user.empty:
            session["username"] = request.form["username"]
            session["role"] = user.iloc[0]["Role"]
            return redirect(url_for("dashboard"))
        return render_template("login.html", error="Invalid credentials")
    return render_template("login.html")

# ------------------ LOGOUT ------------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))

# ------------------ DASHBOARD ------------------
@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html",
                           user=session["username"],
                           role=session["role"])

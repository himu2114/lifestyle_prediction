import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

st.set_page_config(
    page_title="Lifestyle Category Predictor",
    layout="centered",
)

st.title("Lifestyle Category Predictor")
st.markdown("Answer a few questions about your daily habits and discover your lifestyle category instantly.")
st.divider()

# ── Build & cache model ───────────────────────────────────────────────────────
@st.cache_resource
def build_model():
    np.random.seed(42)
    n = 1500

    gender_opts     = ["Male", "Female"]
    age_opts        = ["18–25", "26–35", "36–45", "46–55", "55+"]
    sleep_opts      = ["Less than 5", "5–6", "7–8", "8+", "Varies"]
    exercise_opts   = ["Rarely", "1–2 times a week", "3–4 times a week", "Daily"]
    meals_opts      = ["Rarely", "Sometimes", "Often", "Always"]
    workhours_opts  = ["Less than 4", "4–6", "More than 6"]
    social_opts     = ["Rarely", "Once a week", "A few times a week", "Daily"]
    workstyle_opts  = ["Mostly alone", "Balanced (both equally)", "Mostly in groups"]

    gender     = np.random.choice(gender_opts,     n)
    age        = np.random.choice(age_opts,        n)
    sleep      = np.random.choice(sleep_opts,      n)
    exercise   = np.random.choice(exercise_opts,   n)
    meals      = np.random.choice(meals_opts,      n)
    workhours  = np.random.choice(workhours_opts,  n)
    social     = np.random.choice(social_opts,     n)
    workstyle  = np.random.choice(workstyle_opts,  n)

    def label(i):
        score = 0
        if sleep[i] in ["7–8", "8+"]: score += 2
        if exercise[i] in ["3–4 times a week", "Daily"]: score += 2
        if meals[i] in ["Often", "Always"]: score += 2
        if social[i] in ["A few times a week", "Daily"]: score += 1
        if workhours[i] == "Less than 4": score += 1
        if score >= 6: return "Healthy"
        if score >= 3: return "Moderate"
        return "Unhealthy"

    labels = [label(i) for i in range(n)]

    def enc(values, opts):
        return [opts.index(v) % len(opts) for v in values]

    df = pd.DataFrame({
        "Gender":        enc(gender,     gender_opts),
        "Age":           enc(age,        age_opts),
        "Sleep":         enc(sleep,      sleep_opts),
        "Exercise":      enc(exercise,   exercise_opts),
        "Healthy Meals": enc(meals,      meals_opts),
        "Work Hours":    enc(workhours,  workhours_opts),
        "Social Time":   enc(social,     social_opts),
        "Work Style":    enc(workstyle,  workstyle_opts),
    })

    le = LabelEncoder()
    y  = le.fit_transform(labels)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(df, y)

    opts = {
        "Gender": gender_opts, "Age": age_opts, "Sleep": sleep_opts,
        "Exercise": exercise_opts, "Healthy Meals": meals_opts,
        "Work Hours": workhours_opts, "Social Time": social_opts,
        "Work Style": workstyle_opts
    }
    return model, le, opts

model, label_enc, options = build_model()

# ── Form ──────────────────────────────────────────────────────────────────────
st.header("👤 Personal Details")
col1, col2 = st.columns(2)
with col1:
    name   = st.text_input("Your Name", placeholder="e.g. Rahul Sharma")
with col2:
    gender = st.selectbox("Gender", options["Gender"])
age = st.selectbox("Age Group", options["Age"])

st.divider()
st.header("😴 Sleep & Exercise")
col1, col2 = st.columns(2)
with col1:
    sleep    = st.selectbox("Sleep Duration (hours/night)", options["Sleep"])
with col2:
    exercise = st.selectbox("Exercise Frequency", options["Exercise"])

st.divider()
st.header("🥗 Diet & Work")
col1, col2 = st.columns(2)
with col1:
    meals     = st.selectbox("Healthy Meals", options["Healthy Meals"])
with col2:
    workhours = st.selectbox("Daily Work Hours", options["Work Hours"])

st.divider()
st.header("🧠 Mental & Social Habits")
col1, col2, col3 = st.columns(3)
with col1:
    social     = st.selectbox("Social Time", options["Social Time"])
with col3:
    workstyle  = st.selectbox("Work Style", options["Work Style"])

st.divider()

# ── Predict Button ────────────────────────────────────────────────────────────
if st.button("🔍 Predict My Lifestyle", type="primary", use_container_width=True):
    input_row = {
        "Gender":        options["Gender"].index(gender),
        "Age":           options["Age"].index(age),
        "Sleep":         options["Sleep"].index(sleep),
        "Exercise":      options["Exercise"].index(exercise),
        "Healthy Meals": options["Healthy Meals"].index(meals),
        "Work Hours":    options["Work Hours"].index(workhours),
        "Social Time":   options["Social Time"].index(social),
        "Work Style":    options["Work Style"].index(workstyle),
    }

    input_df     = pd.DataFrame([input_row])
    pred_encoded = model.predict(input_df)[0]
    pred_label   = label_enc.inverse_transform([pred_encoded])[0]
    proba        = model.predict_proba(input_df)[0]
    confidence   = proba.max() * 100

    emoji_map = {"Healthy": "💚", "Moderate": "🟡", "Unhealthy": "🔴"}
    tips_map  = {
        "Healthy":   "Great job! Keep maintaining your healthy habits — sleep well, exercise regularly, and stay positive.",
        "Moderate":  "You're on the right track! Try improving sleep quality, adding more exercise, and eating healthier meals.",
        "Unhealthy": "Don't worry — small changes make a big difference! Start with better sleep and adding light exercise daily.",
    }

    greeting = f"Hello {name.strip()}! " if name.strip() else ""

    st.success(f"{emoji_map[pred_label]} {greeting}Your Lifestyle Category is: **{pred_label}** (Confidence: {confidence:.1f}%)")
    st.info(tips_map[pred_label])

    st.subheader("📊 Prediction Probability Breakdown")
    proba_df = pd.DataFrame({
        "Lifestyle Category": label_enc.classes_,
        "Probability (%)":    (proba * 100).round(1)
    }).sort_values("Probability (%)", ascending=False)
    st.bar_chart(proba_df.set_index("Lifestyle Category"))

    st.subheader("📝 Your Input Summary")
    summary = pd.DataFrame({
        "Field": ["Name", "Gender", "Age", "Sleep", "Exercise",
                  "Healthy Meals", "Work Hours", "Social Time", "Work Style"],
        "Your Answer": [name if name.strip() else "—", gender, age, sleep, exercise,
                        meals, workhours, social, workstyle]
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)


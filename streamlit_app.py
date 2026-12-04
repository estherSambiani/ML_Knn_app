"""Human KNN: tea or coffee? (live demo)
Group 2, K-Nearest Neighbours, AIMS Senegal.

Streamlit version of the Flask app. Same cleaning, scaling, KNN and baseline.
Run locally with:  streamlit run streamlit_app.py
"""
import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_NAME = os.path.join(HERE, "class_survey_clean.csv")
FEATURES = ["height", "sleep hours", "travel time"]
VALID_RANGE = {"height": (140, 210), "sleep hours": (0, 12), "travel time": (0, 120)}
ORANGE = "#C25400"

st.set_page_config(page_title="Human KNN: tea or coffee?", page_icon="☕", layout="centered")


# ---------------------------------------------------------------- back end
def clean_survey(raw_survey):
    """Works on the clean CSV or on the raw survey file (last 4 columns)."""
    survey = raw_survey.iloc[:, -4:].copy()
    survey.columns = FEATURES + ["beverage"]
    survey["beverage"] = survey["beverage"].astype(str).str.strip().str.capitalize()
    survey.loc[~survey["beverage"].isin(["Tea", "Coffee"]), "beverage"] = np.nan
    for feature in FEATURES:
        survey[feature] = pd.to_numeric(survey[feature], errors="coerce")
    metres = survey["height"] < 3  # heights written in metres -> cm
    survey.loc[metres, "height"] = survey.loc[metres, "height"] * 100
    for feature, (low, high) in VALID_RANGE.items():  # impossible values -> missing
        bad = (survey[feature] < low) | (survey[feature] > high)
        survey.loc[bad, feature] = np.nan
    return survey.dropna().reset_index(drop=True)


def predict_volunteer(X, y, height, sleep_hours, travel_time, k, scaled=True):
    volunteer = pd.DataFrame([[height, sleep_hours, travel_time]], columns=X.columns)
    if scaled:
        scaler = StandardScaler().fit(X)
        space_students, space_volunteer = scaler.transform(X), scaler.transform(volunteer)
    else:
        space_students, space_volunteer = X.values, volunteer.values
    knn = KNeighborsClassifier(n_neighbors=k).fit(space_students, y)
    distances, positions = knn.kneighbors(space_volunteer)
    rows = []
    for dist, pos in zip(distances[0], positions[0]):
        rows.append({
            "Student": int(pos) + 1,
            "Height": float(X.iloc[pos, 0]),
            "Sleep": float(X.iloc[pos, 1]),
            "Travel": float(X.iloc[pos, 2]),
            "Beverage": str(y.iloc[pos]),
            "Distance": round(float(dist), 2),
        })
    votes = {"Tea": 0, "Coffee": 0}
    for row in rows:
        votes[row["Beverage"]] += 1
    return rows, votes, str(knn.predict(space_volunteer)[0])


@st.cache_data
def load_data():
    survey = clean_survey(pd.read_csv(CSV_NAME))
    X, y = survey[FEATURES], survey["beverage"]
    baseline = str(DummyClassifier(strategy="most_frequent").fit(X, y).predict(X.iloc[:1])[0])
    counts = {k: int(v) for k, v in y.value_counts().items()}
    return X, y, baseline, counts


X, y, BASELINE, COUNTS = load_data()
N = len(X)

# ---------------------------------------------------------------- state
DEFAULTS = {"res": None, "shown": False, "done": False, "n": 0, "ok_knn": 0, "ok_base": 0}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

ss = st.session_state


def find_neighbours():
    k = max(1, min(int(ss.k), N))
    scaled = bool(ss.scaled)
    h, s, t = float(ss.height), float(ss.sleep), float(ss.travel)
    rows, votes, prediction = predict_volunteer(X, y, h, s, t, k, scaled)
    flip = [(kk, predict_volunteer(X, y, h, s, t, kk, scaled)[2]) for kk in (1, 3, 5, 7) if kk <= N]
    ss.res = {"k": k, "scaled": scaled, "rows": rows, "votes": votes, "prediction": prediction, "flip": flip}
    ss.shown, ss.done = False, False


def reveal():
    ss.shown = True


def answer(choice):
    ss.n += 1
    ss.ok_knn += int(ss.res["prediction"] == choice)
    ss.ok_base += int(BASELINE == choice)
    ss.done = True


def reset_score():
    ss.n = ss.ok_knn = ss.ok_base = 0


def pill(label, big=False):
    colour = ORANGE if label == "Tea" else "#000"
    size = "font-size:clamp(60px,12vw,130px);line-height:1.1;padding:0 .3em;border-radius:.2em;font-weight:800;" if big \
        else "font-size:16px;padding:1px 14px;border-radius:999px;font-weight:700;"
    return f'<span style="background:{colour};color:#fff;display:inline-block;{size}">{label}</span>'


# ---------------------------------------------------------------- page
st.markdown(f"<h1 style='color:{ORANGE};font-weight:800;margin-bottom:0'>Human KNN: tea or coffee?</h1>",
            unsafe_allow_html=True)
st.caption("K-Nearest Neighbours, Group 2, AIMS Senegal. Voluntary and anonymous: nothing is saved.")
st.markdown(f"**{N} students** loaded: Tea {COUNTS.get('Tea', 0)}, Coffee {COUNTS.get('Coffee', 0)}. "
            f"Baseline answer: always **{BASELINE}**.")

st.markdown(f"<h2 style='color:{ORANGE}'>The volunteer</h2>", unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
c1.number_input("Height (cm)", min_value=100, max_value=230, value=168, step=1, key="height")
c2.number_input("Sleep (hours)", min_value=0.0, max_value=24.0, value=5.0, step=0.5, key="sleep")
c3.number_input("Travel (minutes)", min_value=0, max_value=300, value=12, step=1, key="travel")

c4, c5 = st.columns([1, 2])
c4.selectbox("K", [1, 3, 5, 7, 9], index=1, key="k")
c5.checkbox("standardised", value=True, key="scaled")

st.button("Find the neighbours", type="primary", on_click=find_neighbours)

g = ss.res
if g:
    st.markdown(f"<h2 style='color:{ORANGE}'>Prediction (let the class guess first)</h2>", unsafe_allow_html=True)
    st.write(f"K = {g['k']}, {'standardised' if g['scaled'] else 'raw'} distances. "
             f"Votes: Tea {g['votes']['Tea']}, Coffee {g['votes']['Coffee']}")

    if not ss.shown:
        st.button("Reveal the prediction", type="primary", on_click=reveal)
    else:
        st.markdown(pill(g["prediction"], big=True), unsafe_allow_html=True)
        if not ss.done:
            st.write("What does the volunteer really prefer?")
            b1, b2, _ = st.columns([1, 1, 2])
            b1.button("Tea", on_click=answer, args=("Tea",), use_container_width=True)
            b2.button("Coffee", on_click=answer, args=("Coffee",), use_container_width=True)

    st.markdown(f"<h2 style='color:{ORANGE}'>The nearest students</h2>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(g["rows"]), hide_index=True, use_container_width=True)

    if ss.shown:
        st.markdown(f"<h2 style='color:{ORANGE}'>The K flip (same volunteer)</h2>", unsafe_allow_html=True)
        flip = pd.DataFrame({"K": [str(f[0]) for f in g["flip"]],
                             "Prediction": [f[1] for f in g["flip"]]}).set_index("K").T
        st.dataframe(flip, use_container_width=True)

if ss.n:
    st.markdown(f"<h2 style='color:{ORANGE}'>Score so far</h2>", unsafe_allow_html=True)
    st.write(f"KNN {ss.ok_knn} / {ss.n} correct. Always {BASELINE}: {ss.ok_base} / {ss.n}.")
    st.button("Reset the score", on_click=reset_score)

st.caption("This is a demonstration of how KNN works, not a tool to guess a drink. "
           "Untick “standardised” to see height take almost all of the distance.")

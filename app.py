import pickle

import pandas as pd
import streamlit as st


FEATURE_COLUMNS = ["batting_team","bowling_team", "venue", 
                   "current_score", "runs_needed", "balls_remaining",
                   "wickets_left", "run_rate", "required_rate", "run_rate_diff"]


def fit_label_map(series):
    classes = sorted(series.astype(str).unique().tolist())
    return {label: index for index, label in enumerate(classes)}


def encode_from_map(mapping, value):
    value = str(value)
    if value not in mapping:
        raise ValueError(f"Value '{value}' not present in training classes")
    return int(mapping[value])


@st.cache_resource
def load_artifacts():
    with open("xgb_model.pkl", "rb") as file_handle:
        model = pickle.load(file_handle)

    matches = pd.read_csv("matches.csv")
    deliveries = pd.read_csv("deliveries.csv")

    df = deliveries.merge(
        matches[["id", "venue", "winner"]],
        left_on="match_id",
        right_on="id",
    )
    df = df[df["inning"] == 2].copy()

    bat_map = fit_label_map(df["batting_team"])
    bowl_map = fit_label_map(df["bowling_team"])
    venue_map = fit_label_map(df["venue"])

    teams = sorted(pd.concat([df["batting_team"], df["bowling_team"]]).astype(str).unique().tolist())
    venues = sorted(df["venue"].dropna().astype(str).unique().tolist())

    return model, bat_map, bowl_map, venue_map, teams, venues


def build_feature_row( batting_team, bowling_team, venue, current_score, target,
                       balls_remaining, wickets_left, bat_map, bowl_map, venue_map ):
    runs_needed = max(target - current_score, 0)
    balls_bowled = 120 - balls_remaining
    overs_bowled = balls_bowled / 6 if balls_bowled > 0 else 0
    run_rate = (current_score / overs_bowled) if overs_bowled > 0 else 0.0
    required_rate = (runs_needed * 6 / balls_remaining) if balls_remaining > 0 else 99.0
    run_rate_diff = run_rate - required_rate

    feature_values = {
        "batting_team": encode_from_map(bat_map, batting_team),
        "bowling_team": encode_from_map(bowl_map, bowling_team),
        "venue": encode_from_map(venue_map, venue),
        "current_score": float(current_score),
        "runs_needed": float(runs_needed),
        "balls_remaining": float(balls_remaining),
        "wickets_left": float(wickets_left),
        "run_rate": float(run_rate),
        "required_rate": float(required_rate),
        "run_rate_diff": float(run_rate_diff),
    }
    return pd.DataFrame([feature_values], columns=FEATURE_COLUMNS)


def main():
    st.set_page_config(page_title="IPL Win Predictor", page_icon="🏏", layout="centered")

    model, bat_map, bowl_map, venue_map, teams, venues = load_artifacts()

    st.title("IPL Win Probability Predictor")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        batting_team = st.selectbox("Batting Team", teams)
        target = st.number_input("Target Score", min_value=1, max_value=350, value=180, step=1)
        current_score = st.number_input("Current Score", min_value=0, max_value=350, value=100, step=1)
        wickets_left = st.slider("Wickets Left", min_value=0, max_value=10, value=6, step=1)

    with col2:
        bowling_options = [team for team in teams if team != batting_team]
        bowling_team = st.selectbox("Bowling Team", bowling_options)
        venue = st.selectbox("Venue", venues)
        overs_completed = st.number_input("Completed Overs", min_value=0, max_value=19, value=12, step=1)
        balls_in_over = st.number_input("Balls in Current Over", min_value=0, max_value=5, value=0, step=1)

    balls_bowled = int(overs_completed) * 6 + int(balls_in_over)
    balls_remaining = max(120 - balls_bowled, 0)
    runs_needed = target - current_score

    if st.button("Predict Win Probability", use_container_width=True):
        if batting_team == bowling_team:
            st.error("Batting team and bowling team must be different.")
            return

        if runs_needed <= 0:
            st.success(f"{batting_team} has already won.")
            return

        if balls_remaining == 0:
            st.warning("No balls remaining. Prediction is not meaningful at innings end.")
            return

        try:
            input_df = build_feature_row( batting_team, bowling_team, venue, current_score, target,
                                          balls_remaining, wickets_left, bat_map, bowl_map, venue_map )
        except ValueError:
            st.error("Selected team or venue was not seen during training.")
            return

        probabilities = model.predict_proba(input_df)[0]
        batting_win = float(probabilities[1])
        bowling_win = float(probabilities[0])

        st.subheader("Win Probability")
        left, right = st.columns(2)
        left.metric(batting_team, f"{batting_win * 100:.1f}%")
        right.metric(bowling_team, f"{bowling_win * 100:.1f}%")
        st.progress(batting_win)

        req_rate = (max(runs_needed, 0) * 6 / balls_remaining) if balls_remaining > 0 else 0
        st.subheader("Current Match State")
        m1, m2, m3 = st.columns(3)
        m1.metric("Runs Needed", f"{max(runs_needed, 0)}")
        m2.metric("Balls Remaining", f"{balls_remaining}")
        m3.metric("Required Rate", f"{req_rate:.2f}")


if __name__ == "__main__":
    main()
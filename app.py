
import streamlit as st
import pandas as pd
import uuid
import os

from src.prediction_service import df, predict_match
from src.agent import stream_agent
from src.cricket_api import get_t20i_match_details, get_t20i_matches


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="CricIntelAI",
    page_icon="🏏",
    layout="wide"
)

st.title("🏏 CricIntelAI")
st.subheader("AI-Powered Men's T20I Analytics")

st.markdown(
    "Predict match winners using historical men's T20I data "
    "and explore cricket statistics with an AI analyst."
)

st.divider()


# =====================================
# CHAT SESSION INITIALIZATION
# =====================================

if "chat_thread_id" not in st.session_state:
    st.session_state.chat_thread_id = str(uuid.uuid4())

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


# New conversation button
if st.sidebar.button("➕ New Conversation", use_container_width=True):
    st.session_state.chat_thread_id = str(uuid.uuid4())
    st.session_state.chat_messages = []
    st.rerun()


# =====================================
# MATCH PREDICTOR
# =====================================

st.header("🏏 Match Winner Predictor")
st.warning(
    "This manual fixture has no official provider metadata attached. "
    "Its T20I status is unverified; this prediction must not be treated "
    "as confirmation that the match is an official T20I."
)

teams = sorted(set(df["team1"]) | set(df["team2"]))
venues = sorted(df["venue"].dropna().unique())

latest_date = df["date"].max().date()

default_date = max(
    pd.Timestamp.today().date(),
    latest_date + pd.Timedelta(days=1)
)

col1, col2 = st.columns(2)

with col1:
    team1 = st.selectbox("Team 1", teams)

with col2:
    available_opponents = [t for t in teams if t != team1]
    team2 = st.selectbox("Team 2", available_opponents)

col3, col4 = st.columns(2)

with col3:
    venue = st.selectbox("Match Venue", venues)

with col4:
    prediction_date = st.date_input(
        "Prediction Date",
        value=default_date,
        min_value=latest_date + pd.Timedelta(days=1)
    )

col5, col6 = st.columns(2)

with col5:
    toss_winner = st.selectbox(
        "Toss Winner",
        [team1, team2]
    )

with col6:
    toss_decision = st.selectbox(
        "Toss Decision",
        ["bat", "field"]
    )


if st.button(
    "🏏 Predict Match Winner (Unverified Fixture)",
    use_container_width=True
):

    try:
        with st.spinner("Analyzing historical cricket data..."):

            result = predict_match(
                team1,
                team2,
                venue,
                prediction_date,
                toss_winner,
                toss_decision
            )

        st.success("Prediction completed!")
        st.warning(
            "Fixture classification: "
            f"{result['fixture_classification'].upper()} (manual input)."
        )

        st.header("Prediction Results")

        st.subheader(
            f"🏆 Predicted Winner: {result['winner']}"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                f"{team1} Win Probability",
                f"{result['team1_probability']:.2f}%"
            )

        with col2:
            st.metric(
                f"{team2} Win Probability",
                f"{result['team2_probability']:.2f}%"
            )

        st.subheader("Win Probability Comparison")

        chart_data = pd.DataFrame({
            "Team": [team1, team2],
            "Win Probability (%)": [
                result["team1_probability"],
                result["team2_probability"]
            ]
        }).set_index("Team")

        st.bar_chart(chart_data)

        st.info(
            f"Historical matches analyzed: "
            f"{result['historical_matches']}"
        )

        st.caption(
            "Probabilities are estimates from a machine learning "
            "model, not guarantees of match outcomes."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")


# =====================================
# VERIFIED T20I MATCH CENTER
# =====================================

st.divider()
st.header("🌍 Verified T20I Match Center")
st.caption(
    "Feeds are requested from API.SH with format=t20i and gender filters. "
    "Each returned match is checked again using its provider format before display."
)

if not os.getenv("CRICKET_API_KEY"):
    st.info("Set CRICKET_API_KEY to load verified API.SH match data.")
else:
    feed_options = {
        "Live": "live",
        "Upcoming": "upcoming",
        "Recent": "recent",
    }
    feed_label = st.selectbox("Match feed", list(feed_options))
    feed = feed_options[feed_label]
    feed_gender = st.selectbox(
        "Feed gender",
        ["men", "women"],
        format_func=lambda value: value.title(),
    )

    st.caption(
        "Refreshing a feed or match detail makes an API.SH request and may "
        "consume provider credits."
    )

    if st.button("Refresh verified T20I feed"):
        try:
            matches = get_t20i_matches(feed, feed_gender)
        except (RuntimeError, ValueError) as error:
            st.error(f"Could not load the T20I feed: {error}")
        else:
            st.session_state["t20i_feed_key"] = (feed, feed_gender)
            st.session_state["t20i_feed_matches"] = matches

    if st.session_state.get("t20i_feed_key") == (feed, feed_gender):
        matches = st.session_state.get("t20i_feed_matches", [])

        if not matches:
            st.info("No verified T20I matches were returned for this feed.")
        else:
            st.success(f"{len(matches)} verified {feed_gender.title()} T20I matches")

            for index, match in enumerate(matches):
                title = match.get("title") or f"Match {match.get('id', index + 1)}"
                state = match.get("state") or match.get("status_text")
                heading = f"{title} · {state}" if state else title
                with st.expander(heading):
                    st.json(match)

            details_options = {
                str(match["id"]): match.get("title", str(match["id"]))
                for match in matches
                if match.get("id") is not None
            }

            if details_options:
                match_id = st.selectbox(
                    "Match details",
                    list(details_options),
                    format_func=lambda value: details_options[value],
                )

                if st.button("Load verified match details"):
                    try:
                        details = get_t20i_match_details(match_id, feed_gender)
                    except (RuntimeError, ValueError) as error:
                        st.error(f"Could not load verified match details: {error}")
                    else:
                        st.session_state["t20i_detail_key"] = (
                            match_id,
                            feed_gender,
                        )
                        st.session_state["t20i_match_details"] = details

                if st.session_state.get("t20i_detail_key") == (
                    match_id,
                    feed_gender,
                ):
                    st.json(st.session_state["t20i_match_details"])


# =====================================
# AI CRICKET ANALYST
# =====================================

st.divider()

st.header("🤖 AI Cricket Analyst")

st.markdown(
    "Ask CricIntelAI about T20I match predictions, "
    "team statistics, historical performance, and cricket analytics."
)


# Display previous messages
for message in st.session_state.chat_messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
user_prompt = st.chat_input(
    "Ask CricIntelAI something about T20I cricket..."
)


if user_prompt:

    # Display user message
    st.session_state.chat_messages.append({
        "role": "user",
        "content": user_prompt
    })

    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Generate streaming AI response
    with st.chat_message("assistant"):

        try:
            response = st.write_stream(
                stream_agent(
                    user_prompt,
                    thread_id=st.session_state.chat_thread_id
                )
            )

            st.session_state.chat_messages.append({
                "role": "assistant",
                "content": response
            })

        except Exception as error:
            st.error(f"AI Analyst error: {error}")


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "CricIntelAI | Men's T20 International Analytics | "
    "Machine Learning + LangChain + Groq"
)

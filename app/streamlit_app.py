import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load(
    "../saved_models/random_forest_model.pkl"
)

# Load encoders
encoders = joblib.load(
    "../saved_models/label_encoder.pkl"
)

st.title("IPL Winner Prediction")

venue = st.text_input("Venue")

bat_first = st.text_input("Bat First Team")

bat_second = st.text_input("Bat Second Team")

innings = st.number_input(
    "Innings",
    min_value=1,
    max_value=2
)

over = st.number_input(
    "Over",
    min_value=0,
    max_value=20
)

ball = st.number_input(
    "Ball",
    min_value=0,
    max_value=6
)

batter_runs = st.number_input("Batter Runs")

extra_runs = st.number_input("Extra Runs")

wicket = st.number_input(
    "Wicket",
    min_value=0,
    max_value=1
)

target_score = st.number_input("Target Score")

if st.button("Predict Winner"):

    input_data = pd.DataFrame([{

        'Venue': venue,
        'Bat First': bat_first,
        'Bat Second': bat_second,
        'Innings': innings,
        'Over': over,
        'Ball': ball,
        'Batter Runs': batter_runs,
        'Extra Runs': extra_runs,
        'Wicket': wicket,
        'Target Score': target_score

    }])

    # Encode input
    for col in ['Venue', 'Bat First', 'Bat Second']:

        le = encoders[col]

        if input_data[col][0] in le.classes_:

            input_data[col] = le.transform(
                input_data[col]
            )

        else:

            st.error(f"Unknown value in {col}")

            st.stop()

    # Prediction
    prediction = model.predict(input_data)

    winner = encoders['Winner'].inverse_transform(
        prediction
    )

    st.success(
        f"Predicted Winner : {winner[0]}"
    )
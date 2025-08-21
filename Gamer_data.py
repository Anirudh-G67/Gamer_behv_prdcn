import streamlit as st
st.title("Predicting the behavior of Gamers")

import pandas as pd
dataset=pd.read_csv("sample_gamer_data.csv")
def label_behavior(row):
    if row['MatchDuration(s)'] <= 450:
        return 'Quit'
    elif row['MatchDuration(s)'] >= 450 and row['FailedAttempts'] >=2 and row['Position'] >= 68:
        return 'Frustrated'
    elif row['MatchDuration(s)'] >= 1000 and row['Position'] <= 30:
        return 'Engaged'
    else:
        return 'Neutral'

dataset['PlayerBehavior'] = dataset.apply(label_behavior, axis=1)
from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
y=le.fit_transform(dataset['PlayerBehavior'])
x=dataset[['MatchDuration(s)', 'FailedAttempts', 'Kills',
       'WalkDist(m)', 'Position']]
from sklearn.linear_model import LogisticRegression
model=LogisticRegression(class_weight='balanced')
model.fit(x,y)

st.write(dataset['PlayerBehavior'].value_counts())

st.write("Enter the necessary data")

match_duration = st.number_input("Match Duration (s)", min_value=0)
failed_attempts = st.number_input("Failed Attempts", min_value=0)
kills = st.number_input("Kills", min_value=0)
position = st.text_input("Position ")

# You may still ask the user for these inputs
did_walk = st.radio("Did you walk?", ["Yes", "No"])
walk=st.text_input("Enter the distance you travelled(in m)") if did_walk == "Yes" else 0.0  # Simulate game-collected value

# Create input DataFrame
X_new = pd.DataFrame([{
    'MatchDuration(s)': match_duration,
    'FailedAttempts': failed_attempts,
    'Kills': kills,
    'WalkDist(m)': walk,
    'Position': position
}])

# Predict and display result
if st.button("Predict Behavior"):
    pred = model.predict(X_new)
    behavior = le.inverse_transform(pred)[0]
    st.success(f"Predicted Player Behavior: **{behavior}**")
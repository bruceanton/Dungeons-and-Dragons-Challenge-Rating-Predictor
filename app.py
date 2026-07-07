# Importing libraries

import streamlit as st
import pandas as pd
import joblib

# Loading in the trained model.

model = joblib.load("models\\cr_predictor_model.pk1")

# Configuring the appearance of the Streamlit webpage.

st.set_page_config(
    page_title="D&D CR Predictor",
    layout="centered"
)

st.title("D&D Monster CR Predictor")
st.caption("Estimate a custom D&D monster's Challenge Rating!")

st.divider()

with st.sidebar:
    st.header("About")
    st.write(
        "This app uses a regression model trained on D&D 5e monster data "
        "to estimate Challenge Rating from its total Hitpoints, Armor Class, Type, Size, Legendary Status, "
        "and ability scores."
    )

st.subheader("Monster Features")

# Spliting the upper interface of four features into two columns for a cleaner look.

col1, col2 = st.columns(2)

with col1:
    hp = st.number_input("Hit Points", min_value=1, value=30)
    type_cleaned = st.selectbox(
        "Creature Type",
        [
            "aberration", "beast", "celestial", "construct", "dragon",
            "elemental", "fey", "fiend", "giant", "humanoid",
            "monstrosity", "ooze", "plant", "undead"
        ]
    )
    is_legendary = st.checkbox("Legendary")

with col2:
    ac = st.number_input("Armor Class", min_value=1, value=13)
    size = st.selectbox(
        "Size",
        ["tiny", "small", "medium", "large", "huge", "gargantuan"]
    )

st.subheader("Ability Scores")

# Creating three stacked columns for six ability score features.

col1, col2, col3 = st.columns(3)

with col1:
    strength = st.slider("STR", 1, 30, 10)
    dexterity = st.slider("DEX", 1, 30, 10)

with col2:
    constitution = st.slider("CON", 1, 30, 10)
    intelligence = st.slider("INT", 1, 30, 10)

with col3:
    wisdom = st.slider("WIS", 1, 30, 10)
    charisma = st.slider("CHA", 1, 30, 10)

# Using the user-selected values to create a one-row dataframe in the same format as the data the model was trained on.

new_monster = pd.DataFrame([{
    "hp": hp,
    "ac": ac,
    "type_cleaned": type_cleaned,
    "size": size,
    "is_legendary": int(is_legendary),
    "str": strength,
    "dex": dexterity,
    "con": constitution,
    "int": intelligence,
    "wis": wisdom,
    "cha": charisma
}])

st.divider()

# Creating the pipeline for the output once the user presses the button to predict challenge rating.

if st.button("Predict Challenge Rating", use_container_width=True):
    prediction = model.predict(new_monster)[0]
    prediction = max(prediction, 0)

    st.metric(
        label="Predicted Challenge Rating",
        value=f"{prediction:.2f}"
    )

    with st.expander("Input Summary"):
        st.dataframe(new_monster, use_container_width=True)
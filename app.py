import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model1.pkl")
columns = joblib.load("columns.pkl")

st.title("✈️ Airline Passenger Satisfaction Prediction")

st.write("Enter Passenger Details")

# Numerical Inputs
Age = st.number_input("Age", 1, 100, 25)
Flight_Distance = st.number_input("Flight Distance", 0, 5000, 1000)
Departure_Delay = st.number_input("Departure Delay (minutes)", 0, 500, 0)
Arrival_Delay = st.number_input("Arrival Delay (minutes)", 0, 500, 0)

# Categorical Inputs
Gender = st.selectbox("Gender", ["Male", "Female"])
Customer_Type = st.selectbox("Customer Type", ["Loyal Customer", "disloyal Customer"])
Type_of_Travel = st.selectbox("Type of Travel", ["Business travel", "Personal Travel"])
Class = st.selectbox("Class", ["Business", "Eco", "Eco Plus"])

# Service Ratings
Inflight_wifi_service = st.slider("Inflight WiFi Service", 0, 5, 3)
Departure_Arrival_time_convenient = st.slider("Departure/Arrival Time Convenient", 0, 5, 3)
Ease_of_Online_booking = st.slider("Ease of Online Booking", 0, 5, 3)
Gate_location = st.slider("Gate Location", 0, 5, 3)
Food_and_drink = st.slider("Food and Drink", 0, 5, 3)
Online_boarding = st.slider("Online Boarding", 0, 5, 3)
Seat_comfort = st.slider("Seat Comfort", 0, 5, 3)
Inflight_entertainment = st.slider("Inflight Entertainment", 0, 5, 3)
Onboard_service = st.slider("On-board Service", 0, 5, 3)
Leg_room_service = st.slider("Leg Room Service", 0, 5, 3)
Baggage_handling = st.slider("Baggage Handling", 0, 5, 3)
Checkin_service = st.slider("Check-in Service", 0, 5, 3)
Inflight_service = st.slider("Inflight Service", 0, 5, 3)
Cleanliness = st.slider("Cleanliness", 0, 5, 3)

# Create dataframe
input_data = pd.DataFrame({
    'Age':[Age],
    'Flight Distance':[Flight_Distance],
    'Departure Delay in Minutes':[Departure_Delay],
    'Arrival Delay in Minutes':[Arrival_Delay],
    'Inflight wifi service':[Inflight_wifi_service],
    'Departure/Arrival time convenient':[Departure_Arrival_time_convenient],
    'Ease of Online booking':[Ease_of_Online_booking],
    'Gate location':[Gate_location],
    'Food and drink':[Food_and_drink],
    'Online boarding':[Online_boarding],
    'Seat comfort':[Seat_comfort],
    'Inflight entertainment':[Inflight_entertainment],
    'On-board service':[Onboard_service],
    'Leg room service':[Leg_room_service],
    'Baggage handling':[Baggage_handling],
    'Checkin service':[Checkin_service],
    'Inflight service':[Inflight_service],
    'Cleanliness':[Cleanliness],
    'Gender':[Gender],
    'Customer Type':[Customer_Type],
    'Type of Travel':[Type_of_Travel],
    'Class':[Class]
})

# One-hot encoding
input_data = pd.get_dummies(input_data)

# Match training columns
input_data = input_data.reindex(columns=columns, fill_value=0)

# Prediction
if st.button("Predict"):

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Passenger is Satisfied 😊")
    else:
        st.error("Passenger is Neutral or Dissatisfied 😞")
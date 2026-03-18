import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

#Title
st.title("Green Building Energy Predictor")
st.write("Adjust the architectural features on the left to predict the building's Heating Load. This tool uses a Random Forest Machine Learning model.")

#Model
@st.cache_resource 
def load_model():
    df = pd.read_csv('ENB2012_data.csv')
    df.columns = ['Relative_Compactness', 'Surface_Area', 'Wall_Area', 'Roof_Area', 
                  'Overall_Height', 'Orientation', 'Glazing_Area', 'Glazing_Area_Distribution', 
                  'Heating_Load', 'Cooling_Load']
    y = df['Heating_Load']
    X = df.drop(columns=['Heating_Load', 'Cooling_Load'])
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

model = load_model()

#Slider Settings
st.sidebar.header("Architecture Parameters")
#(Label, Minimum Value, Maximum Value, Default Starting Value)
compactness = st.sidebar.slider("Relative Compactness", 0.6, 1.0, 0.8)
surface_area = st.sidebar.slider("Surface Area", 500.0, 850.0, 650.0)
wall_area = st.sidebar.slider("Wall Area", 245.0, 420.0, 300.0)
roof_area = st.sidebar.slider("Roof Area", 110.0, 220.0, 150.0)
height = st.sidebar.slider("Overall Height", 3.0, 8.0, 7.0)
orientation = st.sidebar.selectbox("Orientation (2:N, 3:E, 4:S, 5:W)", [2, 3, 4, 5])
glazing_area = st.sidebar.slider("Glazing Area", 0.0, 0.5, 0.25)
glazing_dist = st.sidebar.slider("Glazing Area Distribution", 0, 5, 2)

#Process
input_data = pd.DataFrame([[compactness, surface_area, wall_area, roof_area, 
                            height, orientation, glazing_area, glazing_dist]], 
                          columns=['Relative_Compactness', 'Surface_Area', 'Wall_Area', 'Roof_Area', 
                                   'Overall_Height', 'Orientation', 'Glazing_Area', 'Glazing_Area_Distribution'])

prediction = model.predict(input_data)[0]

#Output
st.subheader("Predicted Heating Load")
st.metric(label="Energy Required (kWh/m²)", value=f"{prediction:.2f}")
st.success("Model trained successfully! Try moving the sliders to see the energy load change in real-time.")

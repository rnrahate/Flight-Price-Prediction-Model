import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Page configuration
st.set_page_config(
    page_title="✈️ Flight Price Predictor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main {
        padding-top: 2rem;
    }
    
    .stSelectbox > div > div > select {
        background-color: #f0f2f6;
        border: 2px solid #4CAF50;
        border-radius: 10px;
        padding: 10px;
    }
    
    .stNumberInput > div > div > input {
        background-color: #f0f2f6;
        border: 2px solid #2196F3;
        border-radius: 10px;
        padding: 10px;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #4CAF50 0%, #45a049 100%);
        color: white;
        border-radius: 25px;
        border: none;
        padding: 15px 30px;
        font-size: 18px;
        font-weight: bold;
        transition: all 0.3s;
        box-shadow: 0 4px 15px rgba(76, 175, 80, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(76, 175, 80, 0.4);
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        color: white;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        margin: 20px 0;
    }
    
    .flight-detail-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 20px;
        border-radius: 15px;
        margin: 10px 0;
        color: white;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        color: white;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }
    
    .sidebar-header {
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4);
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin-bottom: 20px;
    }
    
    .info-box {
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        color: #2c3e50;
    }
</style>
""", unsafe_allow_html=True)

# Load models and data
@st.cache_data
def load_models_and_data():
    try:
        # Get the base directory relative to this script
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        MODELS_DIR = os.path.join(BASE_DIR, "models")

        # Load model and preprocessing objects
        model = joblib.load(os.path.join(MODELS_DIR, "flight_rf_model.pkl"))
        scaler = joblib.load(os.path.join(MODELS_DIR, "flight_scaler.pkl"))
        encoder = joblib.load(os.path.join(MODELS_DIR, "flight_encoder.pkl"))
        feature_names = joblib.load(os.path.join(MODELS_DIR, "flight_feature_names.pkl"))

        # Load CSV (assuming it’s in the project root alongside app.py)
        summary = pd.read_csv(os.path.join(BASE_DIR, "flight_summary.csv"))

        return model, scaler, encoder, summary, feature_names, True

    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None, None, False

# Header with animation effect
st.markdown("""
<div style="text-align: center; padding: 2rem 0;">
    <h1 style="
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #45B7D1, #96CEB4);
        background-size: 400% 400%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem;
        font-weight: bold;
        animation: gradient 3s ease infinite;
    ">
        ✈️ Flight Price Predictor
    </h1>
    <p style="font-size: 1.2rem; color: #666; margin-top: 1rem;">
        🎯 Get instant flight price predictions with our AI-powered tool
    </p>
</div>

<style>
    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
</style>
""", unsafe_allow_html=True)

# Load models
model, scaler, encoder, summary, feature_names, models_loaded = load_models_and_data()

if not models_loaded:
    st.stop()

# Sidebar
st.sidebar.markdown("""
<div class="sidebar-header">
    <h2>🛩️ Flight Search</h2>
    <p>Configure your flight details</p>
</div>
""", unsafe_allow_html=True)

# Get options from encoder
airline_options = list(encoder.categories_[0])
source_options = list(encoder.categories_[1])
destination_options = list(encoder.categories_[2])
# remove options that contain 'info' (like "No info")
additional_info_options = [opt for opt in encoder.categories_[3] if "info" not in str(opt).lower()]

# Sidebar inputs with enhanced styling
with st.sidebar:
    st.markdown("### 🏢 Airline Selection")
    airline = st.selectbox("Choose your preferred airline", airline_options, 
                          help="Select from available airlines")
    
    st.markdown("### 📍 Route Planning")
    col1, col2 = st.columns(2)
    with col1:
        source = st.selectbox("From", source_options, help="Departure city")
    
    # Filter destinations to exclude source
    filtered_destination_options = [city for city in destination_options if city != source]
    with col2:
        destination = st.selectbox("To", filtered_destination_options, help="Arrival city")
    
    st.markdown("### ℹ️ Additional Information")
    additional_info = st.selectbox("Flight Type", additional_info_options,
                                  help="Additional flight information")
    
    st.markdown("### 📅 Travel Date")
    col1, col2, col3 = st.columns(3)
    with col1:
        date = st.number_input("Day", min_value=1, max_value=31, value=15)
    with col2:
        month = st.number_input("Month", min_value=1, max_value=12, value=5)
    with col3:
        year = st.number_input("Year", min_value=2019, max_value=2025, value=2019)

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    # Flight route visualization
    st.markdown("### 🗺️ Flight Route")
    
    # Determine total_stops for the selected combination (default to 1)
    row_for_route = summary[
        (summary['Airline'] == airline) & 
        (summary['Source'] == source) & 
        (summary['Destination'] == destination)
    ]
    if not row_for_route.empty:
        total_stops_route = int(row_for_route['Total_Stops'].values[0])
    else:
        total_stops_route = 1

    # Build stops labels
    stops = [f"Stop {i+1}" for i in range(total_stops_route - 1)] if total_stops_route > 1 else []
    labels = [f'📍 {source}'] + stops + [f'🎯 {destination}']
    x_positions = np.linspace(0, 1, len(labels))

    fig_route = go.Figure()
    fig_route.add_trace(go.Scatter(
        x=x_positions, y=[0.5] * len(labels),
        mode='lines+markers+text',
        line=dict(color='#4CAF50', width=8),
        marker=dict(size=20, color=['#FF6B6B'] + ['#FFD700'] * (len(labels)-2) + ['#4ECDC4']),
        text=labels,
        textposition='top center',
        textfont=dict(size=16, color='#2c3e50'),
        showlegend=False
    ))
    
    fig_route.update_layout(
        title=f"Route: {source} → {destination}",
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        height=200,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig_route, use_container_width=True)

with col2:
    # Quick stats
    st.markdown("### 📊 Quick Stats")
    
    route_data = summary[
        (summary['Source'] == source) & 
        (summary['Destination'] == destination)
    ]
    
    if not route_data.empty:
        avg_stops = route_data['Total_Stops'].mean()
        st.metric("Avg Stops", f"{avg_stops:.1f}", "stops")
        
        avg_duration = route_data['Dep_Hr'].mean()  # Simplified
        st.metric("Typical Departure", f"{int(avg_duration):02d}:00", "hour")
    else:
        st.info("No historical data for this route")

# Get flight details from summary for precise values
row = summary[
    (summary['Airline'] == airline) &
    (summary['Source'] == source) &
    (summary['Destination'] == destination)
]

if not row.empty:
    total_stops = int(row['Total_Stops'].values[0])
    dep_hr = int(row['Dep_Hr'].values[0])
    dep_min = int(row['Dep_min'].values[0])
    arrival_hr = int(row['Arrival_Hr'].values[0])
    arrival_min = int(row['Arrival_min'].values[0])
else:
    total_stops = 1
    dep_hr = 10
    dep_min = 0
    arrival_hr = 12
    arrival_min = 0

# Calculate duration
dep_time = datetime(2000, 1, 1, dep_hr, dep_min)
arrival_time = datetime(2000, 1, 1, arrival_hr, arrival_min)
if arrival_time < dep_time:
    arrival_time += timedelta(days=1)

duration_td = arrival_time - dep_time
duration_hours = duration_td.total_seconds() / 3600
duration_str = f"{int(duration_td.total_seconds() // 3600)}h {int((duration_td.total_seconds() % 3600) // 60)}m"

# Flight details display
st.markdown("### ✈️ Flight Details Preview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <h3>🛑 Stops</h3>
        <h2>{total_stops}</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <h3>🛫 Departure</h3>
        <h2>{dep_hr:02d}:{dep_min:02d}</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <h3>🛬 Arrival</h3>
        <h2>{arrival_hr:02d}:{arrival_min:02d}</h2>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <h3>⏱️ Duration</h3>
        <h2>{duration_str}</h2>
    </div>
    """, unsafe_allow_html=True)

# Prediction section
st.markdown("### 🎯 Price Prediction")

# Create input data
input_dict = {
    'Total_Stops': [total_stops],
    'Duration_in_hours': [duration_hours],
    'Dep_Hr': [dep_hr],
    'Dep_min': [dep_min],
    'Arrival_Hr': [arrival_hr],
    'Arrival_min': [arrival_min],
    'Date': [date],
    'Month': [month],
    'Year': [year],
    'Airline': [airline],
    'Source': [source],
    'Destination': [destination],
    'Additional_Info': [additional_info]
}

input_df = pd.DataFrame(input_dict)

# Encode categorical variables
cat_cols = ['Airline', 'Source', 'Destination', 'Additional_Info']
input_encoded = encoder.transform(input_df[cat_cols])
encoded_cols = encoder.get_feature_names_out(cat_cols)
input_encoded_df = pd.DataFrame(input_encoded, columns=encoded_cols, index=input_df.index)
input_df = pd.concat([input_df.drop(cat_cols, axis=1), input_encoded_df], axis=1)
input_df = input_df.reindex(columns=feature_names, fill_value=0)
input_scaled = scaler.transform(input_df)

# Predict button with enhanced styling
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if st.button("🚀 Predict Flight Price", key="predict_btn"):
        with st.spinner('🔮 Predicting flight price...'):
            prediction = model.predict(input_scaled)[0]
            
            # Display prediction with animation
            st.markdown(f"""
            <div class="prediction-card">
                <h2>💰 Predicted Flight Price</h2>
                <h1 style="font-size: 3rem; margin: 20px 0;">₹{prediction:,.0f}</h1>
                <p style="font-size: 1.2rem;">Based on your flight preferences</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Price comparison chart
            st.markdown("### 📈 Price Analysis")
            
            # Use historical stats for comparison; guard missing Price column
            if 'Price' in summary.columns:
                min_hist = float(summary['Price'].min())
                avg_hist = float(summary['Price'].mean())
                max_hist = float(summary['Price'].max())
            else:
                min_hist = prediction * 0.7
                avg_hist = prediction
                max_hist = prediction * 1.5

            price_ranges = {
                'Your Selection': float(prediction),
                'Min Historical': min_hist,
                'Average Historical': avg_hist,
                'Max Historical': max_hist
            }
            
            fig_price = px.bar(
                x=list(price_ranges.keys()),
                y=list(price_ranges.values()),
                title="Price Comparison"
            )
            
            fig_price.update_layout(
                height=400,
                showlegend=False,
                xaxis_title="Category",
                yaxis_title="Price (₹)"
            )
            
            st.plotly_chart(fig_price, use_container_width=True)
            
            # Detailed flight summary
            st.markdown("### 📋 Booking Summary")
            
            summary_data = {
                'Detail': ['✈️ Airline', '📍 Route', '📅 Date', '⏰ Departure', 
                          '🛬 Arrival', '⏱️ Duration', '🛑 Stops', 'ℹ️ Type'],
                'Information': [
                    airline,
                    f"{source} → {destination}",
                    f"{date:02d}-{month:02d}-{year}",
                    f"{dep_hr:02d}:{dep_min:02d}",
                    f"{arrival_hr:02d}:{arrival_min:02d}",
                    duration_str,
                    f"{total_stops} stop{'s' if total_stops != 1 else ''}",
                    additional_info
                ]
            }
            
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Detail": st.column_config.TextColumn(
                        "Flight Detail",
                        width="medium"
                    ),
                    "Information": st.column_config.TextColumn(
                        "Value",
                        width="large"
                    )
                }
            )
            
            # Success message
            st.success("🎉 Prediction completed! Happy flying! ✈️")

# Footer
st.markdown("""
<div style="text-align: center; padding: 3rem 0; margin-top: 3rem; 
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); 
            border-radius: 15px; color: white;">
    <h3>✈️ Flight Price Predictor</h3>
    <p>Powered by Machine Learning | Built with Streamlit <br> 😊 Developed by Me! 😊</p>
    <p>🌟 Safe travels and happy flying! 🌟</p>
</div>
""", unsafe_allow_html=True)

# Add some interactive elements in the sidebar
with st.sidebar:
    st.markdown("---")
    st.markdown("### 💡 Tips")
    st.markdown("""
    <div class="info-box">
        <strong>💰 Save Money:</strong><br>
        • Book 2-3 weeks in advance<br>
        • Compare multiple airlines<br>
        • Consider flexible dates
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <strong>⏰ Best Times:</strong><br>
        • Tuesday-Thursday flights<br>
        • Early morning departures<br>
        • Off-peak seasons
    </div>
    """, unsafe_allow_html=True)

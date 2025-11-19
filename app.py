import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from streamlit_gsheets import GSheetsConnection
from statsmodels.tsa.arima.model import ARIMA
import numpy as np
from datetime import timedelta

st.set_page_config(page_title="Beetle Tracker", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F4F7F0;
        color: #2F3E1B;
    }
    h1, h2, h3 {
        color: #4A5D23;
        font-family: 'Helvetica Neue', sans-serif;
    }
    div.stButton > button {
        background-color: #4A5D23;
        color: white;
        border-radius: 5px;
        border: none;
    }
    div[data-testid="stMetricValue"] {
        color: #4A5D23;
    }
    .stDataFrame {
        border: 1px solid #8F9C76;
    }
    </style>
    """,
    unsafe_allow_html=True
)

conn = st.connection("gsheets", type=GSheetsConnection)

def parse_mass_stats(df_raw):
    clean_data = []
    
    species_groups = [
        ("Dorcus titanus castanicolor", 0),
        ("Goliathus Goliatus", 5),
        ("Dynastes tityus", 10)
    ]

    for species, start_col in species_groups:
        if start_col + 4 < len(df_raw.columns):
            sub = df_raw.iloc[1:, start_col:start_col+5].copy()
            sub.columns = ["Date", "Weight", "Food", "Container", "Notes"]
            sub["Species"] = species
            sub = sub.dropna(subset=["Date", "Weight"])
            clean_data.append(sub)
    
    if clean_data:
        final_df = pd.concat(clean_data)
        final_df["Weight"] = pd.to_numeric(final_df["Weight"], errors="coerce")
        final_df["Date"] = pd.to_datetime(final_df["Date"], format="%d/%m/%Y", errors="coerce")
        return final_df.sort_values("Date")
    return pd.DataFrame()

def get_forecast(df_species):
    df_species = df_species.sort_values("Date")
    if len(df_species) < 3:
        return None, None, None
    
    series = df_species.set_index("Date")["Weight"]
    try:
        model = ARIMA(series, order=(1, 1, 0))
        model_fit = model.fit()
        forecast_result = model_fit.get_forecast(steps=3)
        forecast_mean = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int(alpha=0.05)
        
        last_date = series.index[-1]
        future_dates = [last_date + timedelta(days=7 * i) for i in range(1, 4)]
        
        return future_dates, forecast_mean, conf_int
    except:
        return None, None, None

try:
    df_mass_raw = conn.read(worksheet="Mass Stats", header=None)
    df_nursery = conn.read(worksheet="Nursery Inventory")
    df_feeding = conn.read(worksheet="Goliad feeding log")
    
    st.title("Beetle Tracker")

    df_mass = parse_mass_stats(df_mass_raw)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Growth Dashboard")
        
        if not df_mass.empty:
            fig = go.Figure()
            
            unique_species = df_mass["Species"].unique()
            colors = ["#4A5D23", "#8F9C76", "#5C4033"]
            
            for idx, species in enumerate(unique_species):
                sp_data = df_mass[df_mass["Species"] == species]
                color = colors[idx % len(colors)]
                
                fig.add_trace(go.Scatter(
                    x=sp_data["Date"], 
                    y=sp_data["Weight"],
                    mode='lines+markers',
                    name=species,
                    line=dict(color=color, width=3)
                ))

                f_dates, f_mean, f_conf = get_forecast(sp_data)
                
                if f_dates is not None:
                    fig.add_trace(go.Scatter(
                        x=f_dates,
                        y=f_mean,
                        mode='lines',
                        name=f"{species} Forecast",
                        line=dict(color=color, dash='dot', width=2),
                        showlegend=False
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=f_dates + f_dates[::-1],
                        y=list(f_conf.iloc[:, 1]) + list(f_conf.iloc[:, 0])[::-1],
                        fill='toself',
                        fillcolor=color,
                        opacity=0.2,
                        line=dict(color='rgba(255,255,255,0)'),
                        name=f"{species} SE",
                        showlegend=False
                    ))

            fig.update_layout(
                title="Weight Trajectory & Forecast",
                plot_bgcolor="#F4F7F0",
                paper_bgcolor="#F4F7F0",
                font=dict(color="#2F3E1B"),
                xaxis=dict(showgrid=True, gridcolor="#DCE3D5"),
                yaxis=dict(showgrid=True, gridcolor="#DCE3D5", title="Weight (g)"),
                margin=dict(l=20, r=20, t=40, b=20),
                hovermode="x unified"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("No mass data available.")

    with col2:
        st.subheader("Goliad Feeding Log")
        st.dataframe(df_feeding, use_container_width=True, hide_index=True)

    st.divider()

    st.subheader("Nursery Inventory")
    st.dataframe(df_nursery, use_container_width=True, hide_index=True)

except Exception as e:
    st.error(f"An error occurred connecting to the data source: {e}")
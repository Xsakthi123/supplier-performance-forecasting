import streamlit as st
import pandas as pd
from prophet import Prophet
import plotly.graph_objs as go

# Function to train the Prophet model
def train_prophet_model(data):
    model = Prophet()
    model.fit(data)
    return model

# Function to make forecasts with the trained model
def make_forecasts(model, periods):
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return forecast

# Function to display performance chart
def display_performance_chart(data):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data['ds'], y=data['y'], mode='lines', name='Performance', line=dict(color='#206bf3')))
    fig.update_layout(title='Supplier Performance', xaxis_title='Date', yaxis_title='Performance Metric', 
                      plot_bgcolor='#f0f2f6', paper_bgcolor='#f0f2f6')
    st.plotly_chart(fig)

def overview_performance_chart(data, selected_month):
    sch_col = f"{selected_month} Sch"
    del_col = f"{selected_month} Del"
    fig = go.Figure()
    fig.add_trace(go.Bar(x=data.index, y=data[sch_col], name='Scheduled', marker_color='#4CB5F5'))
    fig.add_trace(go.Bar(x=data.index, y=data[del_col], name='Delivered', marker_color='#1F3F49'))
    fig.update_layout(title='Monthly Supplier Performance', xaxis_title='Parts No', yaxis_title='Performance Metric',
                      plot_bgcolor='#f0f2f6', paper_bgcolor='#f0f2f6', barmode='group')
    pie_fig = go.Figure()
    pie_fig.add_trace(go.Pie(labels=['Scheduled', 'Delivered'], 
                             values=[data[sch_col].sum(), data[del_col].sum()], 
                             marker=dict(colors=['#4CB5F5', '#1F3F49'])))
    pie_fig.update_layout(title='Scheduled vs Delivered')

    # Display charts side by side
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(fig)
    with col2:
        st.plotly_chart(pie_fig)

def analytics_performance_chart(historical_data, forecast):
    # Create a line chart for historical and forecasted data
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=historical_data['ds'], y=historical_data['y'], mode='lines', name='Historical Data', line=dict(color='#4CB5F5')))
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], mode='lines', name='Forecast', line=dict(color='#D32D41')))
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_lower'], mode='lines', fill=None, line=dict(color='rgba(0,100,80,0.2)'), name='Lower Bound'))
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_upper'], mode='lines', fill='tonexty', line=dict(color='#1F3F49'), name='Upper Bound'))
    fig.update_layout(title='Supplier Performance Prediction', xaxis_title='Date', yaxis_title='Performance Metric', 
                      plot_bgcolor='#f0f2f6', paper_bgcolor='#f0f2f6')
    
    # Create a bar chart for forecasted data
    bar_fig = go.Figure()
    bar_fig.add_trace(go.Bar(x=forecast['ds'], y=forecast['yhat'], name='Forecasted Performance', marker_color='#4CB5F5'))
    bar_fig.update_layout(title='Forecasted Performance', xaxis_title='Date', yaxis_title='Performance Metric', 
                          plot_bgcolor='#f0f2f6', paper_bgcolor='#f0f2f6')

    # Display charts side by side
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(fig)
    with col2:
        st.plotly_chart(bar_fig)

def main():
    # Load historical data
    historical_data = pd.read_csv("performance2.csv")
    analytics_data = pd.read_csv("analytics_data.csv")

    # Streamlit App Title and Introduction
    st.set_page_config(page_title=" Dashboard", layout='wide', initial_sidebar_state='expanded')
    st.title(" Dashboard")
    st.markdown("""
        <style>
            body {
                font-family: 'Arial', sans-serif;
                background-color: #f0f2f6;
                color: #333;
            }
            [data-testid="stSidebarContent"] {
                padding: 20px;
                background-color:ced4da;
                box-shadow: 0 0 10px rgba(0, 0, 0, 0.1);
                font-color:#ffffff;
            }
            .sidebar .title{
                color: #ffffff;
            }
            h1, h2, h3, h4, h5, h6 {
                color: #000000;
            }
            .stButton {
                background-color: #206bf3;
                color: #fff;
                border-color: #206bf3;
                border-radius: 5px;
                padding: 8px 16px;
                font-size: 14px;
                transition: background-color 0.3s ease;
            }
            .stButton:hover {
                background-color: #1854c1;
                border-color: #1854c1;
            }
            .stSelectbox {
                padding: 8px;
                border-radius: 5px;
                border: 1px solid #ccc;
            }
        </style>
    """, unsafe_allow_html=True)

    # Sidebar - Overview or Analytics Page selection with icons
    st.sidebar.markdown("<h1 style='text-align: left; color: #000000;font-size:48px'>Supplier performancce forecasting</h1>", unsafe_allow_html=True)
    st.sidebar.title('Supply :blue[Vision]')
    st.sidebar.title('Navigation')
    page = st.sidebar.radio("Go to", ("Overview", "Analytics"))

    if page == "Overview":
        st.sidebar.markdown("### Overview")
        st.markdown("### Overview")

        # Display Supplier Names and Details
        supplier_names = historical_data['Supplier Name'].unique()
        selected_supplier = st.selectbox("Select Supplier Name", supplier_names)

        if selected_supplier:
            supplier_details = historical_data[historical_data['Supplier Name'] == selected_supplier].drop(columns=['Supplier Name'])
            st.subheader(f"Supplier Details: {selected_supplier}")
            st.write(supplier_details)

            # Display Performance Chart
            st.subheader("Performance Chart")
            selected_month = st.selectbox("Select Month", ['Jan', 'Feb', 'Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
            overview_performance_chart(supplier_details, selected_month)

    elif page == "Analytics":
        st.sidebar.markdown("### Analytics")
        st.markdown("### Analytics")

        # Sidebar - User input for supplier selection
        suppliers = [f"Y{i}" for i in range(1, 11)]
        selected_supplier = st.sidebar.selectbox("Select Supplier", suppliers)
        analytics_data.rename(columns={selected_supplier: 'y'}, inplace=True)

        # Train the Prophet model
        prophet_model = train_prophet_model(analytics_data[['ds', 'y']])

        # Sidebar - User input for forecasting
        forecast_period = st.sidebar.slider("Forecast Period", 0,30, 60)

        # Make forecasts
        forecast = make_forecasts(prophet_model, forecast_period)

        # Display forecasted data
        st.subheader("Predicted Data")
        st.write(forecast.tail(forecast_period))

        # Plot historical and forecasted data using Plotly
        analytics_performance_chart(analytics_data, forecast)

if __name__ == "__main__":
    main()

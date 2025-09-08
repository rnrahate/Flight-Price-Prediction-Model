# ✈️ Flight Price Prediction Model

This project is a flight price prediction model that predicts the price of a flight based on various features like airline, source, destination, date, and duration. The model is deployed as a web application using Streamlit.

## ✨ Features

*   **Flight Price Prediction:** Predicts the price of a flight with high accuracy.
*   **Interactive UI:** A user-friendly web interface to interact with the model.
*   **Data Visualization:** Visualizes the flight route and price comparisons.
*   **Real-time Predictions:** Get instant flight price predictions.

## 📸 App Preview

![App Screenshot 1](images/Screenshot_1.png)
![App Screenshot 2](images/Screenshot_2.png)

## App Link (Deployed on Streamlit)

https://rnrahate-flight-price-prediction-model-app-momdgy.streamlit.app/


## 🛠️ Tools Used

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/Flight-Price-Prediction-Model.git
    cd Flight-Price-Prediction-Model
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    venv\Scripts\activate
    ```

3.  **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(You will need to create a `requirements.txt` file)*

## 🏃‍♀️ Usage

1.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```

2.  **Open your browser** and navigate to `http://localhost:8501`.

## 🧠 Model Training

The machine learning model was trained using a Random Forest Regressor on a dataset of flight prices. The notebook `flight_price.ipynb` contains the complete code for data preprocessing, model training, and evaluation.

The following models and data files are used in the application:

*   `flight_rf_model.pkl`: The trained Random Forest model.
*   `flight_scaler.pkl`: The scaler used to scale the numerical features.
*   `flight_encoder.pkl`: The encoder used to encode the categorical features.
*   `flight_feature_names.pkl`: The list of feature names used in the model.
*   `flight_summary.csv`: A summary of the flight data.

## 📂 Files and Directories

```
.
├── app.py                  # The Streamlit web application
├── flight_price.ipynb      # Jupyter notebook for model training
├── flight_price.xlsx       # The raw dataset
├── flight_summary.csv      # A summary of the flight data
├── models/
│   ├── flight_encoder.pkl
│   ├── flight_feature_names.pkl
│   ├── flight_rf_model.pkl
│   └── flight_scaler.pkl
├── README.md               # This file
└── venv/                     # Virtual environment
```

## 🙏 Acknowledgements

*   [Streamlit Documentation](https://docs.streamlit.io/)
*   [Scikit-learn Documentation](https://scikit-learn.org/stable/)

HAPPY CODING!

# 🏍️ Used Bike Price Prediction (ANN)

An end-to-end deep learning project that predicts the resale price (₹) of a used motorcycle using an Artificial Neural Network, with a Streamlit web app for live predictions.

🔗 **Live demo:** [Try the app here](https://used-bike-price-prediction-o8gg7f5xpgmxkft6zqcxdj.streamlit.app/)

## Features
- Dataset of **2,50,000** used-bike records (brand, model, age, kms driven, owner type, engine cc, mileage, city, seller type, condition, insurance, ABS, ex-showroom price)
- Missing-value imputation, MinMax scaling and One-Hot encoding in a single `ColumnTransformer` pipeline (fitted on train data only)
- Baseline ANN, then hyperparameter tuning with **Optuna**
- Streamlit app (deployed on Streamlit Community Cloud) to estimate the price of any bike

## Results (test set)

| Model | MAE (₹) | RMSE (₹) | MAPE | R² |
|---|---|---|---|---|
| Baseline ANN | 3,064 | 4,504 | 5.64% | 0.9873 |
| Tuned ANN (Optuna) | 3,033 | 4,436 | 5.53% | 0.9877 |

Train, validation and test errors are very close, so the model is not overfitting.

**Best hyperparameters:** 1 hidden layer, 96 ReLU units, dropout 0.113, Adam (lr ≈ 0.000286), batch size 256, `glorot_normal` initializer.

## Project structure
```
├── ANN_used_Bike_price_prediction.ipynb   # EDA, preprocessing, training, tuning, evaluation
├── app.py                                 # Streamlit app
├── used_bike_prices.csv                   # Dataset
├── model.keras                            # Trained ANN
├── preprocessor.pkl                       # Fitted ColumnTransformer
├── y_scaler.pkl                           # Fitted target scaler
├── requirements.txt
└── README.md
```

## Run locally
```bash
git clone https://github.com/Nagarajugoud0611/Used-bike-price-prediction.git
cd Used-bike-price-prediction
pip install -r requirements.txt
streamlit run app.py
```
The app opens at `http://localhost:8501`.

## Note on the data
The dataset is **synthetic**: prices were generated from depreciation rules (age, usage, condition, owners, city, etc.) plus random noise. It is meant for learning and demonstrating the ANN workflow, so the metrics will not carry over directly to real-world listings.

## Tech stack
Python, TensorFlow/Keras, scikit-learn, Optuna, pandas, NumPy, Matplotlib, Seaborn, Streamlit

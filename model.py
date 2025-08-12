import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from geopy.distance import geodesic
from sklearn.preprocessing import StandardScaler
import pickle


data = pd.read_csv("D:/train.csv")


data['Delivery_person_Age'] = pd.to_numeric(data['Delivery_person_Age'], errors='coerce')
data['Delivery_person_Ratings'] = pd.to_numeric(data['Delivery_person_Ratings'], errors='coerce')
data['multiple_deliveries'] = pd.to_numeric(data['multiple_deliveries'], errors='coerce')


data['Time_taken(min)'] = data['Time_taken(min)'].str.extract(r'(\d+)').astype(int)


data['distance'] = data.apply(
    lambda row: geodesic(
        (row['Restaurant_latitude'], row['Restaurant_longitude']),
        (row['Delivery_location_latitude'], row['Delivery_location_longitude'])
    ).km, axis=1
)


data['Time_Orderd'] = pd.to_datetime(data['Time_Orderd'], format='%H:%M:%S', errors='coerce')
data['Time_Order_picked'] = pd.to_datetime(data['Time_Order_picked'], format='%H:%M:%S', errors='coerce')
data['pickup_delay'] = (data['Time_Order_picked'] - data['Time_Orderd']).dt.total_seconds() / 60


data['order_hour'] = data['Time_Orderd'].dt.hour
data['order_day_of_week'] = data['Time_Orderd'].dt.dayofweek

features = ['Delivery_person_Age', 'Delivery_person_Ratings', 'distance', 
            'pickup_delay', 'Vehicle_condition', 'order_hour', 'order_day_of_week']
data = data[features + ['Time_taken(min)']].dropna()


X = data.drop('Time_taken(min)', axis=1)
y = data['Time_taken(min)']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

rf_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['auto', 'sqrt']
}
rf_model = RandomForestRegressor(random_state=42)
rf_random = RandomizedSearchCV(estimator=rf_model, param_distributions=rf_params, n_iter=50, cv=5, random_state=42, n_jobs=-1)
rf_random.fit(X_train, y_train)
rf_model_optimized = rf_random.best_estimator_


xgb_params = {
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 6, 10],
    'n_estimators': [100, 200, 300],
    'subsample': [0.8, 1.0]
}
xgb_model = XGBRegressor(random_state=42)
xgb_random = RandomizedSearchCV(estimator=xgb_model, param_distributions=xgb_params, n_iter=50, cv=5, random_state=42, n_jobs=-1)
xgb_random.fit(X_train, y_train)
xgb_model_optimized = xgb_random.best_estimator_

with open('rf_model_optimized.pkl', 'wb') as f:
    pickle.dump(rf_model_optimized, f)
with open('xgb_model_optimized.pkl', 'wb') as f:
    pickle.dump(xgb_model_optimized, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
def haversine_distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))

def dummy_manhatten(lat1, lon1, lat2, lon2):
    a = haversine_distance(lat1, lon1, lat1, lon2)
    d = haversine_distance(lat1, lon1, lat2, lon1)
    return a + d

def bearing_angle(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    y = np.sin(dlon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return np.degrees(np.arctan2(y, x))

def load_data(path):
    return pd.read_csv(path)

def prepare_data(df):
    df = df.copy()
    df.drop(columns=['id'], inplace=True, errors='ignore')
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
    df['dayofweek'] = df.pickup_datetime.dt.dayofweek
    df['month'] = df.pickup_datetime.dt.month
    df['hour'] = df.pickup_datetime.dt.hour
    df['dayofyear'] = df.pickup_datetime.dt.dayofyear
    df['log_trip_duration'] = np.log1p(df.trip_duration)

    df['haversine'] = haversine_distance(df['pickup_latitude'], df['pickup_longitude'],
                                         df['dropoff_latitude'], df['dropoff_longitude'])

    df['manhattan'] = dummy_manhatten(df['pickup_latitude'], df['pickup_longitude'],
                                      df['dropoff_latitude'], df['dropoff_longitude'])

    df['bearing'] = bearing_angle(df['pickup_latitude'], df['pickup_longitude'],
                                  df['dropoff_latitude'], df['dropoff_longitude'])

    # Add speed feature: km/h = distance_km / (duration_sec / 3600)
    df['speed'] = df['haversine'] / (df['log_trip_duration'].apply(np.expm1) / 3600)

    df.drop(columns=['pickup_datetime', 'trip_duration'], inplace=True)
    return df

def define_features():
    numeric_features = ['pickup_latitude', 'pickup_longitude', 'dropoff_latitude', 'dropoff_longitude',
                        'haversine', 'manhattan', 'bearing', 'speed']
    categorical_features = ['dayofweek', 'month', 'hour', 'dayofyear', 'passenger_count']
    return numeric_features, categorical_features

def build_preprocessor(numeric_features, categorical_features):
    return ColumnTransformer([
        ('ohe', OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ('poly', PolynomialFeatures(degree=2, include_bias=False), numeric_features),
        ('scaling', StandardScaler(), numeric_features)
    ],remainder='passthrough')
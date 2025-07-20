from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
def evaluate_model(model, df, features, name):
    y_pred = model.predict(df[features])

    r2 = r2_score(df['log_trip_duration'], y_pred)
    
    rmse = np.sqrt(mean_squared_error(df['log_trip_duration'], y_pred))
    mertrics = {
        'RMSE': float(rmse),
        'R2': float(r2)
        } 
    print(f"{name} RMSE = {rmse:.4f} - R2 = {r2:.4f}")
    
    return mertrics
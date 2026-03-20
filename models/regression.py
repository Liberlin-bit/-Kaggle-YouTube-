import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


class RegressionModel:
    def __init__(self, use_ridge=False):
        self.model: LinearRegression | Ridge | None = None
        self.scaler = StandardScaler()
        self.feature_names: list | None = None
        self.use_ridge = use_ridge
    
    def train(self, X, y, test_size=0.2, random_state=42):
        self.feature_names = X.columns.tolist()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        if self.use_ridge:
            self.model = Ridge(alpha=1.0, random_state=random_state)
        else:
            self.model = LinearRegression()
        
        self.model.fit(X_train_scaled, y_train)
        
        y_pred = self.model.predict(X_test_scaled)
        
        performance = {
            'r2_score': r2_score(y_test, y_pred),
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred)
        }
        
        importance = pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': self.model.coef_,
            'importance': np.abs(self.model.coef_)
        }).sort_values('importance', ascending=False)
        
        feature_names_list: list[str] = self.feature_names if self.feature_names is not None else []
        coefficients_list: list[float] = self.model.coef_.tolist()
        
        return {
            'performance': performance,
            'feature_importance': importance.to_dict('records'),
            'top_features': dict(zip(
                importance['feature'].head(10).tolist(), 
                [float(x) for x in importance['importance'].head(10).tolist()]
            )),
            'model_coefficients': dict(zip(feature_names_list, coefficients_list)),
            'intercept': float(self.model.intercept_)
        }
    
    def predict(self, X) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def get_feature_importance(self):
        if self.model is None:
            return None
        
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': np.abs(self.model.coef_)
        }).sort_values('importance', ascending=False)


def run_regression(features_df, target_series, use_ridge=False):
    model = RegressionModel(use_ridge=use_ridge)
    results = model.train(features_df, target_series)
    results['scaler'] = model.scaler
    results['model'] = model
    return results

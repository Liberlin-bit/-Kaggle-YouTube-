import json
import pandas as pd
import numpy as np


class Predictor:
    def __init__(self, regression_model, scaler, feature_names, feature_engineering_module):
        self.model = regression_model
        self.scaler = scaler
        self.feature_names = feature_names
        self.feature_module = feature_engineering_module
    
    def predict(self, features_dict):
        if self.model is None or self.scaler is None:
            return {
                'predicted_views': None,
                'error': '模型未训练，请先运行完整分析流程'
            }
        
        features_df = self._dict_to_dataframe(features_dict)
        
        if features_df is None:
            return {
                'predicted_views': None,
                'error': '特征格式无效'
            }
        
        X_scaled = self.scaler.transform(features_df)
        prediction = self.model.predict(X_scaled)
        
        predicted_views = float(max(0, prediction[0]))
        
        return {
            'predicted_views': predicted_views,
            'formatted': self._format_views(predicted_views),
            'confidence': self._get_confidence_level(),
            'input_features': features_dict,
            'unit': 'views'
        }
    
    def _dict_to_dataframe(self, features_dict):
        if isinstance(features_dict, str):
            try:
                features_dict = json.loads(features_dict)
            except json.JSONDecodeError:
                return None
        
        required_features = [
            'publish_hour', 'publish_day_of_week', 'publish_month',
            'is_weekend', 'engagement_rate', 'title_length',
            'description_length', 'duration_minutes', 'category_id',
            'channel_avg_views'
        ]
        
        features_df = pd.DataFrame(index=[0])
        
        for feature in self.feature_names:
            if feature in features_dict:
                features_df[feature] = float(features_dict[feature])
            elif feature == 'publish_hour' and 'hour' in features_dict:
                features_df[feature] = float(features_dict['hour'])
            elif feature == 'publish_day_of_week' and 'day' in features_dict:
                features_df[feature] = float(features_dict['day'])
            elif feature == 'duration_minutes' and 'duration' in features_dict:
                features_df[feature] = float(features_dict['duration']) / 60
            elif feature == 'category_id' and 'category' in features_dict:
                features_df[feature] = float(features_dict['category'])
            elif feature == 'channel_avg_views' and 'channel_avg' in features_dict:
                features_df[feature] = float(features_dict['channel_avg'])
            elif feature == 'title_length' and 'title' in features_dict:
                features_df[feature] = float(len(features_dict['title']))
            elif feature == 'engagement_rate':
                features_df[feature] = 0.03
            elif feature == 'description_length':
                features_df[feature] = float(features_dict.get('description', '').__len__())
            elif feature == 'publish_month':
                features_df[feature] = float(features_dict.get('month', 1))
            elif feature == 'is_weekend':
                features_df[feature] = float(features_dict.get('is_weekend', 0))
            else:
                features_df[feature] = 0.0
        
        features_df = features_df.reindex(columns=self.feature_names, fill_value=0)
        features_df = features_df.replace([np.inf, -np.inf], 0)
        features_df = features_df.fillna(0)
        
        return features_df
    
    def _format_views(self, views):
        if views >= 1_000_000:
            return f"{views/1_000_000:.2f}M"
        elif views >= 1_000:
            return f"{views/1_000:.2f}K"
        else:
            return f"{int(views)}"
    
    def _get_confidence_level(self):
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'coef_'):
            return {
                'level': 'medium',
                'note': '基于线性回归模型的预测，置信度中等'
            }
        return {
            'level': 'low',
            'note': '模型置信度较低，建议结合历史数据分析'
        }
    
    def evaluate_on_data(self, X_test, y_test):
        if self.model is None:
            return {'error': '模型未训练'}
        
        y_pred = self.model.predict(X_test)
        
        from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error
        
        y_test_arr = np.array(y_test)
        y_pred_arr = np.array(y_pred)
        
        mask = y_test_arr > 0
        if not mask.all():
            y_test_arr = y_test_arr[mask]
            y_pred_arr = y_pred_arr[mask]
        
        r2 = r2_score(y_test_arr, y_pred_arr)
        mae = mean_absolute_error(y_test_arr, y_pred_arr)
        mape = mean_absolute_percentage_error(y_test_arr, y_pred_arr) * 100 if len(y_test_arr) > 0 else 0
        
        return {
            'r2_score': float(r2),
            'mae': float(mae),
            'mape_percent': float(mape),
            'formatted_mae': self._format_views(mae),
            'n_samples': len(y_test_arr),
            'evaluation': self._get_evaluation_text(r2, mae, mape)
        }
    
    def _get_evaluation_text(self, r2, mae, mape):
        if r2 > 0.9:
            quality = "优秀"
        elif r2 > 0.7:
            quality = "良好"
        elif r2 > 0.5:
            quality = "中等"
        else:
            quality = "较差"
        
        return {
            'quality': quality,
            'summary': f"模型质量{quality}，R²={r2:.3f}，平均误差{mape:.1f}%"
        }


def create_predictor_from_pipeline(pipeline):
    reg_results = pipeline.results.get('model', {})
    features = pipeline.features
    
    feature_cols = [col for col in features.columns] if features is not None else []
    
    scaler = pipeline.models.get('regression', {}).get('scaler')
    if scaler is None:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        if features is not None:
            scaler.fit(features[feature_cols])
    
    from models.regression import RegressionModel
    fake_model = type('FakeModel', (), {})()
    
    if 'model_coefficients' in reg_results:
        coeffs = reg_results['model_coefficients']
        coef_list = [coeffs.get(f, 0) for f in feature_cols]
        fake_model.coef_ = np.array(coef_list)
        fake_model.intercept_ = reg_results.get('intercept', 0)
        
        def predict(X):
            return np.dot(X, fake_model.coef_) + fake_model.intercept_
        fake_model.predict = predict
    
    from features.feature_engineering import build_all_features
    predictor = Predictor(fake_model, scaler, feature_cols, build_all_features)
    
    return predictor


def run_prediction(features_dict, api_key=None, api_url=None):
    from pipeline.pipeline import DecisionPipeline
    import os
    
    pipeline = DecisionPipeline()
    pipeline.run(use_llm=False)
    
    predictor = create_predictor_from_pipeline(pipeline)
    return predictor.predict(features_dict)
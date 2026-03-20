import json
import pandas as pd
import os

if 'OMP_NUM_THREADS' not in os.environ:
    os.environ['OMP_NUM_THREADS'] = '2'

from data.dataloader import YouTubeDataLoader
from data.preprocessor import DataPreprocessor
from features.feature_engineering import build_all_features
from models.regression import run_regression
from models.clustering import run_clustering
from models.statistics import run_statistics
from fusion.fusion import fuse_results, to_json
from explain.explain import explain_model, generate_summary_report
from llm.llm_agent import LLMAgent


class DecisionPipeline:
    def __init__(self, config=None):
        self.config = config or self._default_config()
        self.models = {}
        self.results = {}
        self.df: pd.DataFrame | None = None
        self.features: pd.DataFrame | None = None
    
    def _default_config(self):
        return {
            'data': {
                'path': 'data/datasets/youtube_trending_videos_global.csv',
                'sample_size': 2000,
                'min_views': 1000
            },
            'preprocessing': {
                'dropna_threshold': 0.5,
                'fillna_strategy': 'median'
            },
            'models': {
                'regression': {
                    'test_size': 0.2,
                    'random_state': 42,
                    'use_ridge': False
                },
                'clustering': {
                    'max_k': 6,
                    'min_k': 2
                }
            },
            'llm': {
                'enabled': True,
                'model_name': 'claude-sonnet-4-20250514',
                'temperature': 0.7,
                'max_tokens': 1500
            },
            'output': {
                'save_results': True,
                'output_dir': 'output'
            }
        }
    
    def run(self, data_path=None, sample_size=None, use_llm=True):
        print("=" * 60)
        print("YouTube视频数据驱动的可解释智能决策系统")
        print("=" * 60)
        print()
        
        if data_path:
            self.config['data']['path'] = data_path
        if sample_size:
            self.config['data']['sample_size'] = sample_size
        
        print("[Step 1/9] 加载数据...")
        raw_data = self.load_data()
        
        print("[Step 2/9] 数据预处理...")
        cleaned_data = self.preprocess_data(raw_data)
        self.df = cleaned_data
        
        print("[Step 3/9] 特征工程...")
        self.features = self.build_features(cleaned_data)
        
        print("[Step 4/9] 统计分析...")
        stat_results = self.run_statistics()
        
        print("[Step 5/9] 回归分析...")
        model_results = self.run_regression()
        
        print("[Step 6/9] 聚类分析...")
        cluster_results = self.run_clustering()
        
        print("[Step 7/9] 结果融合...")
        fused_results = self.fuse_all(stat_results, model_results, cluster_results)
        
        print("[Step 8/9] 可解释性分析...")
        explanation = self.explain(fused_results)
        
        print("[Step 9/9] LLM决策...")
        if use_llm and self.config['llm']['enabled']:
            llm_decision = self.generate_llm_decision(fused_results, explanation)
        else:
            print("  (跳过LLM分析)")
            llm_decision = None
        
        self.results = {
            'stat': stat_results,
            'model': model_results,
            'cluster': cluster_results,
            'fused': fused_results,
            'explanation': explanation,
            'decision': llm_decision
        }
        
        print()
        print("=" * 60)
        print("系统执行完成！")
        print("=" * 60)
        
        return self.results
    
    def load_data(self):
        data_path = self.config['data']['path']
        sample_size = self.config['data']['sample_size']
        min_views = self.config['data']['min_views']
        
        if not os.path.exists(data_path):
            print(f"  警告: {data_path} 不存在，使用模拟数据")
            from data.dataloader import generate_simulated_data
            df = generate_simulated_data(n_samples=sample_size)
        else:
            loader = YouTubeDataLoader(
                data_path=data_path,
                sample_size=sample_size
            )
            df = loader.load_data()
            
            if min_views > 0:
                df = loader.filter_data(df, min_views=min_views)
        
        print(f"  加载了 {len(df)} 条数据")
        return df
    
    def preprocess_data(self, data):
        preprocessor = DataPreprocessor()
        cleaned = preprocessor.clean_data(data)
        print(f"  清洗后剩余 {len(cleaned)} 条数据")
        return cleaned
    
    def build_features(self, df):
        features = build_all_features(df)
        print(f"  构建了 {len(features.columns)} 个特征")
        return features
    
    def run_statistics(self):
        from models.statistics import run_statistics
        return run_statistics(self.df, self.features)
    
    def run_regression(self):
        if self.features is None:
            raise ValueError("Features not initialized. Run build_features first.")
        
        feature_cols = [col for col in self.features.columns]
        X = self.features[feature_cols]
        y = self.df['video_view_count'] if self.df is not None else None
        if y is None:
            raise ValueError("DataFrame not initialized.")
        
        reg_config = self.config['models']['regression']
        results = run_regression(
            X, y,
            use_ridge=reg_config.get('use_ridge', False)
        )
        
        self.models['regression'] = results
        return results
    
    def run_clustering(self):
        cluster_config = self.config['models']['clustering']
        results = run_clustering(
            self.features,
            max_k=cluster_config.get('max_k', 6),
            n_clusters=cluster_config.get('n_clusters', None)
        )
        
        self.models['clustering'] = results
        return results
    
    def fuse_all(self, stat_results, model_results, cluster_results):
        return fuse_results(stat_results, model_results, cluster_results)
    
    def explain(self, fused_results):
        return explain_model(self.features, self.models.get('regression', {}), fused_results)
    
    def generate_llm_decision(self, fused_results, explanation):
        try:
            llm_config = self.config['llm']
            agent = LLMAgent(
                model_name=llm_config.get('model_name', 'claude-sonnet-4-20250514')
            )
            decision = agent.generate_strategy(fused_results, explanation)
            print(f"  LLM生成建议成功 (使用了 {decision.get('usage', {}).get('output_tokens', 0)} tokens)")
            return decision
        except Exception as e:
            print(f"  LLM调用失败: {str(e)}")
            return None
    
    def save_results(self, output_path=None):
        if output_path is None:
            output_dir = self.config['output']['output_dir']
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, 'results.json')
        else:
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
        
        import numpy as np
        
        def safe_convert(obj):
            if obj is None:
                return None
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.bool_):
                return bool(obj)
            if pd.isna(obj):
                return None
            if hasattr(obj, '__dict__'):
                return str(obj)
            return obj
        
        results_copy = self._deep_clean_results(self.results, safe_convert)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_copy, f, default=safe_convert, indent=2, ensure_ascii=False)
        
        print(f"结果已保存到: {output_path}")
        
        report_path = output_path.replace('.json', '_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(generate_summary_report(self.results.get('explanation', {})))
        print(f"报告已保存到: {report_path}")
    
    def _deep_clean_results(self, obj, convert_func):
        if isinstance(obj, dict):
            return {k: self._deep_clean_results(v, convert_func) for k, v in obj.items() if k not in ['model', 'scaler', 'optimal_info']}
        elif isinstance(obj, list):
            return [self._deep_clean_results(item, convert_func) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self._deep_clean_results(item, convert_func) for item in obj)
        else:
            return convert_func(obj)
    
    def print_summary(self):
        print("\n" + "=" * 60)
        print("【分析结果摘要】")
        print("=" * 60)
        
        fused = self.results.get('fused', {})
        explanation = self.results.get('explanation', {})
        
        print("\n[统计洞察]")
        stat = fused.get('stat', {})
        time_info = stat.get('time', {})
        if time_info.get('best_hours'):
            print(f"  最佳发布时间: {time_info['best_hours']}点")
        
        category_info = stat.get('category', {})
        if category_info.get('top_categories'):
            print(f"  热门类别: {category_info['top_categories'][:3]}")
        
        print("\n[模型性能]")
        model = self.results.get('model', {})
        perf = model.get('performance', {})
        if perf:
            print(f"  R²分数: {perf.get('r2_score', 0):.3f}")
            print(f"  RMSE: {perf.get('rmse', 0):.0f}")
        
        print("\n[聚类分析]")
        cluster = fused.get('cluster', {})
        print(f"  聚类数量: {cluster.get('n_clusters', 0)}")
        print(f"  轮廓系数: {cluster.get('silhouette_score', 0):.3f}")
        
        print("\n[可操作建议]")
        insights = explanation.get('actionable_insights', [])
        for i, insight in enumerate(insights[:5], 1):
            print(f"  {i}. {insight}")
        
        print("\n[LLM决策建议]")
        decision = self.results.get('decision')
        if decision:
            if decision.get('core_insights'):
                print("  【核心结论】")
                for insight in decision['core_insights'][:3]:
                    print(f"    • {insight[:150]}{'...' if len(insight) > 150 else ''}")
            
            if decision.get('content_strategy'):
                print("  【内容策略】")
                for strategy in decision['content_strategy'][:3]:
                    print(f"    • {strategy[:150]}{'...' if len(strategy) > 150 else ''}")
            
            if decision.get('timing_strategy'):
                print("  【时间策略】")
                for timing in decision['timing_strategy'][:2]:
                    print(f"    • {timing[:150]}{'...' if len(timing) > 150 else ''}")
            
            if decision.get('risks'):
                print(" 【风险提示】")
                for risk in decision['risks'][:2]:
                    print(f" ⚠ {risk[:150]}{'...' if len(risk) > 150 else ''}")
        elif decision and decision.get('raw_response'):
            print(f"  {decision['raw_response'][:500]}...")

        print("\n" + "=" * 60)
    
    def predict(self, features_dict):
        from models.predictor import Predictor
        import numpy as np
        
        if self.features is None:
            print("错误: 模型未训练，请先运行完整分析流程")
            return {'error': '模型未训练'}
        
        if self.models.get('regression') is None:
            print("错误: 回归模型不存在")
            return {'error': '回归模型不存在'}
        
        reg_results = self.models.get('regression', {})
        model_obj = reg_results.get('model')
        scaler = reg_results.get('scaler')
        feature_cols = [col for col in self.features.columns]
        
        features_df = self._prepare_features(features_dict, feature_cols)
        if features_df is None:
            return {'error': '特征格式无效'}
        
        if model_obj is not None and hasattr(model_obj, 'predict'):
            prediction = model_obj.predict(features_df)
        else:
            X_scaled = scaler.transform(features_df)
            coeffs = reg_results.get('model_coefficients', {})
            intercept = reg_results.get('intercept', 0)
            coef_list = [coeffs.get(f, 0) for f in feature_cols]
            prediction = np.dot(X_scaled, coef_list) + intercept
        
        predicted_views = float(max(0, prediction[0]))
        
        def format_views(v):
            if v >= 1_000_000:
                return f"{v/1_000_000:.2f}M"
            elif v >= 1_000:
                return f"{v/1_000:.2f}K"
            return f"{int(v)}"
        
        perf = reg_results.get('performance', {})
        r2 = perf.get('r2_score', 0)
        
        result = {
            'predicted_views': predicted_views,
            'formatted': format_views(predicted_views),
            'input_features': features_dict,
            'model_info': {
                'r2_score': r2,
                'quality': '优秀' if r2 > 0.9 else '良好' if r2 > 0.7 else '中等' if r2 > 0.5 else '较差'
            },
            'formatted_input': self._format_features_for_display(features_dict)
        }
        
        return result
    
    def _prepare_features(self, features_dict, feature_cols):
        import pandas as pd
        import numpy as np
        
        if isinstance(features_dict, str):
            import json
            try:
                features_dict = json.loads(features_dict)
            except:
                return None
        
        features_df = pd.DataFrame(index=[0])
        
        field_mapping = {
            'hour': 'publish_hour',
            'day': 'publish_day_of_week',
            'month': 'publish_month',
            'duration': 'duration_minutes',
            'category': 'category_id',
            'channel_avg': 'channel_avg_views'
        }
        
        for feature in feature_cols:
            if feature in features_dict:
                features_df[feature] = float(features_dict[feature])
            else:
                mapped_key = None
                for short_key, full_key in field_mapping.items():
                    if full_key == feature and short_key in features_dict:
                        mapped_key = short_key
                        break
                
                if mapped_key:
                    features_df[feature] = float(features_dict[mapped_key])
                elif feature == 'title_length' and 'title' in features_dict:
                    features_df[feature] = float(len(features_dict['title']))
                elif feature == 'engagement_rate':
                    features_df[feature] = features_dict.get('engagement_rate', 0.03)
                elif feature == 'description_length':
                    features_df[feature] = float(len(features_dict.get('description', '')))
                elif feature == 'is_weekend' and 'day' in features_dict:
                    features_df[feature] = 1.0 if features_dict['day'] in [5, 6] else 0.0
                elif feature == 'relative_to_channel_avg' and 'channel_avg' in features_dict:
                    features_df[feature] = 1.0
                else:
                    features_df[feature] = 0.0
        
        features_df = features_df.reindex(columns=feature_cols, fill_value=0)
        features_df = features_df.replace([np.inf, -np.inf], 0)
        features_df = features_df.fillna(0)
        
        return features_df
    
    def _format_features_for_display(self, features_dict):
        import json
        if isinstance(features_dict, str):
            features_dict = json.loads(features_dict)
        
        display = {}
        key_names = {
            'hour': '发布时间(小时)',
            'day': '星期(0-6)',
            'month': '月份',
            'duration': '时长(秒)',
            'category': '类别ID',
            'title': '标题',
            'description': '描述',
            'channel_avg': '频道平均播放量'
        }
        
        for k, v in features_dict.items():
            display_name = key_names.get(k, k)
            display[display_name] = v
        
        return display
    
    def evaluate(self):
        if self.features is None or self.df is None:
            return {'error': '数据或特征未初始化'}
        
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error
        import numpy as np
        
        feature_cols = [col for col in self.features.columns]
        X = self.features[feature_cols]
        y = self.df['video_view_count']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        reg_results = self.models.get('regression', {})
        model = reg_results.get('model', {})
        scaler = reg_results.get('scaler')
        
        if model is None or scaler is None:
            return {'error': '模型未训练'}
        
        X_test_scaled = scaler.transform(X_test)
        y_pred = model.predict(X_test_scaled)
        
        y_test_arr = np.array(y_test)
        y_pred_arr = np.array(y_pred)
        
        mask = y_test_arr > 0
        y_test_arr = y_test_arr[mask]
        y_pred_arr = y_pred_arr[mask]
        
        r2 = r2_score(y_test_arr, y_pred_arr)
        mae = mean_absolute_error(y_test_arr, y_pred_arr)
        mape = mean_absolute_percentage_error(y_test_arr, y_pred_arr) * 100 if len(y_test_arr) > 0 else 0
        
        def format_views(v):
            if v >= 1_000_000:
                return f"{v/1_000_000:.2f}M"
            elif v >= 1_000:
                return f"{v/1_000:.2f}K"
            return f"{int(v)}"
        
        return {
            'r2_score': float(r2),
            'mae': float(mae),
            'mape_percent': float(mape),
            'formatted_mae': format_views(mae),
            'n_test_samples': len(y_test_arr),
            'quality': '优秀' if r2 > 0.9 else '良好' if r2 > 0.7 else '中等' if r2 > 0.5 else '较差',
            'summary': f"测试集{len(y_test_arr)}样本，R²={r2:.3f}，平均误差{mape:.1f}%"
        }

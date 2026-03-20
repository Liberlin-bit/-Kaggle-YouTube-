import pandas as pd
import numpy as np


class StatisticsAnalyzer:
    def __init__(self):
        pass
    
    def basic_statistics(self, df, target_cols=None):
        if target_cols is None:
            target_cols = [
                'video_view_count', 'video_like_count', 
                'video_comment_count', 'engagement_rate'
            ]
        
        available_cols = [col for col in target_cols if col in df.columns]
        stats = {}
        
        for col in available_cols:
            data = df[col].dropna()
            if len(data) > 0:
                stats[col] = {
                    'mean': float(data.mean()),
                    'median': float(data.median()),
                    'std': float(data.std()),
                    'min': float(data.min()),
                    'max': float(data.max()),
                    'q25': float(data.quantile(0.25)),
                    'q75': float(data.quantile(0.75)),
                    'count': int(len(data))
                }
        
        return stats
    
    def time_analysis(self, df):
        time_cols = {
            'hour': 'publish_hour',
            'day_of_week': 'publish_day_of_week',
            'month': 'publish_month'
        }
        
        results = {}
        
        for name, col in time_cols.items():
            if col in df.columns and 'video_view_count' in df.columns:
                grouped = df.groupby(col)['video_view_count'].agg(['mean', 'count', 'median'])
                grouped = grouped.sort_values('mean', ascending=False)
                
                results[f'{name}_stats'] = {
                    int(idx): {
                        'mean_views': float(row['mean']),
                        'count': int(row['count']),
                        'median_views': float(row['median'])
                    }
                    for idx, row in grouped.iterrows()
                }
                
                if name == 'hour':
                    best_hours = grouped.head(3).index.tolist()
                    results['best_hours'] = [int(h) for h in best_hours]
                    results['best_hour_mean'] = float(grouped.iloc[0]['mean'])
        
        if 'is_weekend' in df.columns and 'video_view_count' in df.columns:
            weekend_stats = df.groupby('is_weekend')['video_view_count'].agg(['mean', 'count'])
            results['weekend_vs_weekday'] = {
                int(idx): float(row['mean']) 
                for idx, row in weekend_stats.iterrows()
            }
        
        if 'is_peak_hour' in df.columns and 'video_view_count' in df.columns:
            peak_stats = df.groupby('is_peak_hour')['video_view_count'].mean()
            results['peak_hour_effect'] = {
                'peak_mean': float(peak_stats.get(1, 0)),
                'off_peak_mean': float(peak_stats.get(0, 0)),
                'improvement_ratio': float(peak_stats.get(1, 0) / peak_stats.get(0, 1)) if peak_stats.get(0, 1) > 0 else 1.0
            }
        
        return results
    
    def category_analysis(self, df):
        if 'category_id' not in df.columns or 'video_view_count' not in df.columns:
            return {}
        
        category_stats = df.groupby('category_id').agg({
            'video_view_count': ['mean', 'count', 'std', 'median'],
            'video_like_count': 'mean',
            'video_comment_count': 'mean',
            'engagement_rate' if 'engagement_rate' in df.columns else 'video_view_count': 'mean'
        }).round(2)
        
        category_stats.columns = ['_'.join(col) for col in category_stats.columns]
        category_stats = category_stats.sort_values('video_view_count_mean', ascending=False)
        
        top_categories = category_stats.head(10).to_dict('index')
        
        return {
            'top_categories': [int(cat) for cat in category_stats.head(5).index.tolist()],
            'category_stats': {
                int(cat): stats for cat, stats in top_categories.items()
            }
        }
    
    def correlation_analysis(self, df, feature_cols=None):
        if feature_cols is None:
            feature_cols = [
                'video_view_count', 'video_like_count', 'video_comment_count',
                'engagement_rate', 'interaction_score', 'title_length',
                'duration_minutes', 'publish_hour', 'channel_subscriber_count'
            ]
        
        available_cols = [col for col in feature_cols if col in df.columns]
        
        if len(available_cols) < 2:
            return {'correlation_matrix': {}, 'top_correlations': {}}
        
        corr_matrix = df[available_cols].corr()
        
        if 'video_view_count' in corr_matrix.columns:
            target_corr = corr_matrix['video_view_count'].drop('video_view_count', errors='ignore')
            target_corr = target_corr.reindex(target_corr.abs().sort_values(ascending=False).index)
            
            top_corr = {
                str(k): float(v) 
                for k, v in target_corr.head(8).items()
            }
        else:
            top_corr = {}
        
        return {
            'correlation_matrix': {
                str(k): {str(k2): float(v2) for k2, v2 in v.items()} 
                for k, v in corr_matrix.to_dict('index').items()
            },
            'top_correlations': top_corr
        }
    
    def country_analysis(self, df):
        if 'video_trending_country' not in df.columns or 'video_view_count' not in df.columns:
            return {}
        
        country_stats = df.groupby('video_trending_country').agg({
            'video_view_count': ['mean', 'count'],
            'video_like_count': 'mean'
        }).round(2)
        
        country_stats.columns = ['avg_views', 'video_count', 'avg_likes']
        country_stats = country_stats.sort_values('avg_views', ascending=False)
        
        return {
            'top_countries': country_stats.head(10).to_dict('index'),
            'country_stats': {
                str(k): v for k, v in country_stats.to_dict('index').items()
            }
        }


def run_statistics(df, features_df=None):
    analyzer = StatisticsAnalyzer()
    
    combined_df = df.copy()
    if features_df is not None:
        combined_df = pd.concat([combined_df.reset_index(drop=True), 
                                features_df.reset_index(drop=True)], axis=1)
    
    return {
        'basic_statistics': analyzer.basic_statistics(combined_df),
        'time_analysis': analyzer.time_analysis(combined_df),
        'category_analysis': analyzer.category_analysis(combined_df),
        'correlation_analysis': analyzer.correlation_analysis(combined_df),
        'country_analysis': analyzer.country_analysis(combined_df)
    }

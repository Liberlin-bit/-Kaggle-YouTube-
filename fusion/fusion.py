import json


def fuse_results(stat_results, model_results, cluster_results):
    fused = {
        'stat': _process_stat_results(stat_results),
        'model': _process_model_results(model_results),
        'cluster': _process_cluster_results(cluster_results),
        'insights': []
    }
    
    fused['insights'] = _generate_fused_insights(fused)
    
    return fused


def _process_stat_results(stat_results):
    stat = {
        'basic': {},
        'time': {},
        'category': {},
        'correlation': {},
        'country': {}
    }
    
    if 'basic_statistics' in stat_results:
        stat['basic'] = stat_results['basic_statistics']
    
    if 'time_analysis' in stat_results:
        stat['time'] = {
            'best_hours': stat_results['time_analysis'].get('best_hours', []),
            'best_hour_mean': stat_results['time_analysis'].get('best_hour_mean', 0),
            'peak_hour_effect': stat_results['time_analysis'].get('peak_hour_effect', {}),
            'weekend_vs_weekday': stat_results['time_analysis'].get('weekend_vs_weekday', {})
        }
    
    if 'category_analysis' in stat_results:
        stat['category'] = {
            'top_categories': stat_results['category_analysis'].get('top_categories', []),
            'category_stats': stat_results['category_analysis'].get('category_stats', {})
        }
    
    if 'correlation_analysis' in stat_results:
        stat['correlation'] = {
            'top_correlations': stat_results['correlation_analysis'].get('top_correlations', {})
        }
    
    if 'country_analysis' in stat_results:
        stat['country'] = {
            'top_countries': list(stat_results['country_analysis'].get('country_stats', {}).keys())[:5]
        }
    
    return stat


def _process_model_results(model_results):
    model = {
        'performance': {},
        'top_features': {},
        'coefficients': {}
    }
    
    if 'performance' in model_results:
        model['performance'] = model_results['performance']
    
    if 'top_features' in model_results:
        model['top_features'] = model_results['top_features']
    
    if 'model_coefficients' in model_results:
        model['coefficients'] = model_results['model_coefficients']
    
    return model


def _process_cluster_results(cluster_results):
    cluster = {
        'n_clusters': 0,
        'profiles': {},
        'silhouette_score': 0
    }
    
    if 'n_clusters' in cluster_results:
        cluster['n_clusters'] = cluster_results['n_clusters']
    
    if 'cluster_stats' in cluster_results:
        cluster['profiles'] = cluster_results['cluster_stats']
    
    if 'silhouette_score' in cluster_results:
        cluster['silhouette_score'] = cluster_results['silhouette_score']
    
    return cluster


def _generate_fused_insights(fused):
    insights = []
    
    if fused['stat']['time'].get('best_hours'):
        hours = fused['stat']['time']['best_hours']
        insights.append(f"最佳发布时间段: {hours}点 (基于平均播放量分析)")
    
    if fused['stat']['time'].get('peak_hour_effect'):
        effect = fused['stat']['time']['peak_hour_effect']
        if effect.get('improvement_ratio', 0) > 1.1:
            insights.append(f"高峰时段(17-21点)表现比其他时段高{((effect['improvement_ratio']-1)*100):.1f}%")
    
    if fused['stat']['category'].get('top_categories'):
        cats = fused['stat']['category']['top_categories'][:3]
        insights.append(f"热门视频类别: {cats}")
    
    if fused['stat']['correlation'].get('top_correlations'):
        top_corrs = list(fused['stat']['correlation']['top_correlations'].items())[:3]
        corr_text = ", ".join([f"{k}({v:.2f})" for k, v in top_corrs])
        insights.append(f"与播放量相关性最高的因素: {corr_text}")
    
    if fused['model'].get('top_features'):
        top_feats = list(fused['model']['top_features'].keys())[:3]
        insights.append(f"模型预测的关键特征: {top_feats}")
    
    if fused['cluster']['n_clusters'] > 0:
        insights.append(f"视频可分为{fused['cluster']['n_clusters']}个群体进行分析")
    
    return insights


def to_json(fused_results, indent=2):
    def convert(obj):
        if hasattr(obj, 'tolist'):
            return obj.tolist()
        if hasattr(obj, 'item'):
            return obj.item()
        return obj
    
    return json.dumps(fused_results, default=convert, indent=indent, ensure_ascii=False)

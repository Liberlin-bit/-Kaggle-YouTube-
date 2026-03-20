import pandas as pd
import numpy as np


def explain_model(features, model_results, fused_results):
    explanation = {
        'feature_importance': _explain_feature_importance(model_results),
        'statistical_evidence': _explain_statistics(fused_results),
        'cluster_interpretation': _explain_clusters(fused_results),
        'actionable_insights': []
    }
    
    explanation['actionable_insights'] = _generate_actionable_insights(explanation)
    
    return explanation


def _explain_feature_importance(model_results):
    if 'top_features' not in model_results or 'model_coefficients' not in model_results:
        return {'ranking': {}, 'explanations': []}
    
    top_features = model_results['top_features']
    coefficients = model_results['model_coefficients']
    
    explanations = []
    for feature, importance in list(top_features.items())[:5]:
        coef = coefficients.get(feature, 0)
        if coef > 0:
            direction = "正向影响（值越大，播放量越高）"
        else:
            direction = "负向影响（值越大，播放量越低）"
        explanations.append(f"{feature}: {direction} (重要性: {importance:.3f})")
    
    return {
        'ranking': top_features,
        'explanations': explanations
    }


def _explain_statistics(fused_results):
    stat = fused_results.get('stat', {})
    
    time_insights = stat.get('time', {})
    category_insights = stat.get('category', {})
    correlation_insights = stat.get('correlation', {})
    
    timing_text = "暂无数据"
    if time_insights.get('best_hours'):
        hours = time_insights['best_hours']
        timing_text = f"推荐发布时间: {hours}点"
    
    category_text = "暂无数据"
    if category_insights.get('top_categories'):
        cats = category_insights['top_categories'][:3]
        category_text = f"推荐类别: {cats}"
    
    top_corr = {}
    if correlation_insights.get('top_correlations'):
        top_corr = dict(list(correlation_insights['top_correlations'].items())[:5])
    
    return {
        'timing': timing_text,
        'category': category_text,
        'top_correlations': top_corr,
        'peak_hour_effect': time_insights.get('peak_hour_effect', {})
    }


def _explain_clusters(fused_results):
    cluster = fused_results.get('cluster', {})
    profiles = cluster.get('profiles', {})
    
    if not profiles:
        return []
    
    interpretations = []
    for cluster_id, profile in profiles.items():
        size = profile.get('size', 0)
        percentage = profile.get('percentage', 0)
        mean_values = profile.get('mean', {})
        
        key_features = sorted(
            mean_values.items(), 
            key=lambda x: abs(x[1]), 
            reverse=True
        )[:3]
        
        interpretations.append({
            'cluster_id': int(cluster_id),
            'size': size,
            'percentage': f"{percentage:.1f}%",
            'key_features': {k: round(v, 2) for k, v in key_features},
            'description': _generate_cluster_description(int(cluster_id), profile)
        })
    
    return sorted(interpretations, key=lambda x: x['size'], reverse=True)


def _generate_cluster_description(cluster_id, profile):
    mean = profile.get('mean', {})
    size = profile.get('size', 0)
    
    descriptions = []
    
    if 'engagement_rate' in mean:
        if mean['engagement_rate'] > 0.05:
            descriptions.append("高互动率")
        elif mean['engagement_rate'] < 0.02:
            descriptions.append("低互动率")
    
    if 'duration_minutes' in mean:
        duration = mean['duration_minutes']
        if duration < 5:
            descriptions.append("短视频")
        elif duration < 15:
            descriptions.append("中等长度视频")
        else:
            descriptions.append("长视频")
    
    if 'publish_hour' in mean:
        hour = int(mean['publish_hour'])
        if 17 <= hour <= 21:
            descriptions.append("晚间发布")
        elif 12 <= hour <= 14:
            descriptions.append("午间发布")
    
    if 'subscriber_rank' in mean:
        rank = mean['subscriber_rank']
        if rank >= 3:
            descriptions.append("大频道主")
        elif rank <= 1:
            descriptions.append("小频道主")
    
    if not descriptions:
        descriptions.append("中等表现")
    
    return f"簇{cluster_id}({size}样本): {', '.join(descriptions)}"


def _generate_actionable_insights(explanation):
    insights = []
    
    feat_imp = explanation['feature_importance']
    if feat_imp.get('ranking'):
        top_feats = list(feat_imp['ranking'].keys())[:3]
        insights.append(f"重点优化方向: {', '.join(top_feats)}")
    
    stat_evidence = explanation['statistical_evidence']
    
    if 'timing' in stat_evidence and '暂无数据' not in stat_evidence['timing']:
        insights.append(stat_evidence['timing'])
    
    if 'category' in stat_evidence and '暂无数据' not in stat_evidence['category']:
        insights.append(stat_evidence['category'])
    
    if stat_evidence.get('peak_hour_effect'):
        effect = stat_evidence['peak_hour_effect']
        if effect.get('improvement_ratio', 0) > 1.1:
            insights.append(
                f"建议在17-21点发布，可获得{((effect['improvement_ratio']-1)*100):.0f}%的播放量提升"
            )
    
    clusters = explanation['cluster_interpretation']
    if clusters:
        large_clusters = [c for c in clusters if '高' in c['description'] or '大频道' in c['description']]
        if large_clusters:
            insights.append(f"主流内容类型: {large_clusters[0]['description']}")
    
    return insights if insights else ["数据量不足以生成具体建议"]


def generate_summary_report(explanation):
    report_lines = [
        "=" * 60,
        "YouTube视频分析可解释性报告",
        "=" * 60,
        "",
        "【特征重要性】",
    ]
    
    if explanation['feature_importance']['explanations']:
        for exp in explanation['feature_importance']['explanations'][:5]:
            report_lines.append(f"  • {exp}")
    else:
        report_lines.append("  暂无数据")
    
    report_lines.extend([
        "",
        "【统计证据】",
        f"  {explanation['statistical_evidence'].get('timing', '暂无数据')}",
        f"  {explanation['statistical_evidence'].get('category', '暂无数据')}",
    ])
    
    if explanation['cluster_interpretation']:
        report_lines.extend([
            "",
            "【聚类分析】",
        ])
        for cluster in explanation['cluster_interpretation'][:3]:
            report_lines.append(f"  • {cluster['description']} (占比{cluster['percentage']})")
    
    if explanation['actionable_insights']:
        report_lines.extend([
            "",
            "【可操作建议】",
        ])
        for insight in explanation['actionable_insights']:
            report_lines.append(f"  • {insight}")
    
    report_lines.append("=" * 60)
    
    return "\n".join(report_lines)

import pandas as pd
import numpy as np

from .time_features import build_time_features
from .engagement_features import build_engagement_features
from .content_features import build_content_features
from .channel_features import build_channel_features


def build_all_features(df):
    if 'video_published_at_parsed' not in df.columns:
        raise ValueError("Please run preprocessor first to parse datetime fields!")
    
    time_feats = build_time_features(df)
    engage_feats = build_engagement_features(df)
    content_feats = build_content_features(df)
    channel_feats = build_channel_features(df)
    
    all_features = pd.concat([
        time_feats.reset_index(drop=True),
        engage_feats.reset_index(drop=True),
        content_feats.reset_index(drop=True),
        channel_feats.reset_index(drop=True)
    ], axis=1)
    
    all_features = all_features.replace([np.inf, -np.inf], np.nan)
    all_features = all_features.fillna(0)
    
    print(f"[FeatureEngineering] Built {len(all_features.columns)} features: "
          f"{list(all_features.columns)}")
    
    return all_features


def get_feature_names():
    return [
        'publish_hour', 'publish_day_of_week', 'publish_month', 
        'is_weekend', 'is_peak_hour', 'trending_gap_days',
        'engagement_rate', 'comment_ratio', 'interaction_score',
        'likes_per_view', 'comments_per_view',
        'title_length', 'title_word_count', 'title_has_numbers',
        'title_has_question', 'description_length', 'has_description',
        'tags_count', 'has_tags', 'duration_minutes', 'duration_category',
        'definition_encoded', 'category_id',
        'subscriber_rank', 'is_large_channel', 'is_medium_channel',
        'log_subscriber_count', 'channel_video_count', 'log_channel_video_count',
        'channel_avg_views', 'relative_to_channel_avg'
    ]

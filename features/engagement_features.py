import pandas as pd
import numpy as np


def build_engagement_features(df):
    df = df.copy()
    
    views = df['video_view_count'].replace(0, 1)
    likes = df['video_like_count'].fillna(0)
    comments = df['video_comment_count'].fillna(0)
    
    df['engagement_rate'] = (likes / views).clip(0, 1)
    df['comment_ratio'] = (comments / views).clip(0, 1)
    df['interaction_score'] = ((likes + comments) / views).clip(0, 1)
    
    df['likes_per_view'] = (likes / views * 100).clip(0, 100)
    df['comments_per_view'] = (comments / views * 100).clip(0, 100)
    
    return df[['engagement_rate', 'comment_ratio', 'interaction_score',
               'likes_per_view', 'comments_per_view']]

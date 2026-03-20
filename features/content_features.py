import pandas as pd
import numpy as np


def build_content_features(df):
    df = df.copy()
    
    if 'video_title' in df.columns:
        df['title_length'] = df['video_title'].str.len().fillna(0)
        df['title_word_count'] = df['video_title'].str.split().str.len().fillna(0)
        df['title_has_numbers'] = df['video_title'].str.contains(r'\d', regex=True).astype(int)
        df['title_has_question'] = df['video_title'].str.contains(r'\?', regex=True).astype(int)
    else:
        df['title_length'] = 0
        df['title_word_count'] = 0
        df['title_has_numbers'] = 0
        df['title_has_question'] = 0
    
    if 'video_description' in df.columns:
        df['description_length'] = df['video_description'].str.len().fillna(0)
        df['has_description'] = (df['description_length'] > 0).astype(int)
    else:
        df['description_length'] = 0
        df['has_description'] = 0
    
    if 'video_tags' in df.columns:
        df['tags_count'] = df['video_tags'].str.count(',') + 1
        df['has_tags'] = (df['tags_count'] > 0).astype(int)
    else:
        df['tags_count'] = 0
        df['has_tags'] = 0
    
    df['duration_minutes'] = df['video_duration_seconds'] / 60
    
    duration_bins = [0, 3, 5, 10, 20, float('inf')]
    duration_cuts = pd.cut(
        df['duration_minutes'], 
        bins=duration_bins,
        labels=False
    )
    df['duration_category'] = pd.Series(duration_cuts).fillna(0).astype(int)
    
    if 'video_definition' in df.columns:
        df['definition_encoded'] = df['video_definition'].map({'hd': 1, 'sd': 0}).fillna(0).astype(int)
    else:
        df['definition_encoded'] = 1
    
    df['category_id'] = df['video_category_id'].fillna(0).astype(int)
    
    return df[['title_length', 'title_word_count', 'title_has_numbers', 
               'title_has_question', 'description_length', 'has_description',
               'tags_count', 'has_tags', 'duration_minutes', 
               'duration_category', 'definition_encoded', 'category_id']]

import pandas as pd


def build_time_features(df):
    df = df.copy()
    
    df['publish_hour'] = df['video_published_at_parsed'].dt.hour
    df['publish_day_of_week'] = df['video_published_at_parsed'].dt.dayofweek
    df['publish_month'] = df['video_published_at_parsed'].dt.month
    df['is_weekend'] = (df['publish_day_of_week'] >= 5).astype(int)
    df['is_peak_hour'] = df['publish_hour'].isin([17, 18, 19, 20, 21]).astype(int)
    
    if 'video_trending_date_parsed' in df.columns:
        gap = (df['video_trending_date_parsed'] - df['video_published_at_parsed'])
        df['trending_gap_days'] = gap.dt.total_seconds() / (24 * 3600)
        df['trending_gap_days'] = df['trending_gap_days'].fillna(0).clip(0, 30)
    else:
        df['trending_gap_days'] = 0
    
    return df[['publish_hour', 'publish_day_of_week', 'publish_month', 
               'is_weekend', 'is_peak_hour', 'trending_gap_days']]

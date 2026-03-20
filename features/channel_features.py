import pandas as pd
import numpy as np


def build_channel_features(df):
    df = df.copy()
    
    if 'channel_subscriber_count' in df.columns:
        subs = df['channel_subscriber_count'].fillna(0)
        
        try:
            df['subscriber_rank'] = pd.qcut(
                subs[subs > 0], 
                q=5, 
                labels=[0, 1, 2, 3, 4],
                duplicates='drop'
            )
            df['subscriber_rank'] = df['subscriber_rank'].fillna(0).astype(int)
        except Exception:
            df['subscriber_rank'] = 2
        
        df['is_large_channel'] = (subs > 1000000).astype(int)
        df['is_medium_channel'] = ((subs > 100000) & (subs <= 1000000)).astype(int)
        
        df['log_subscriber_count'] = np.log1p(subs)
    else:
        df['subscriber_rank'] = 2
        df['is_large_channel'] = 0
        df['is_medium_channel'] = 0
        df['log_subscriber_count'] = 0
    
    if 'channel_video_count' in df.columns:
        df['channel_video_count'] = df['channel_video_count'].fillna(0)
        df['log_channel_video_count'] = np.log1p(df['channel_video_count'])
    else:
        df['channel_video_count'] = 0
        df['log_channel_video_count'] = 0
    
    if 'channel_id' in df.columns and 'video_view_count' in df.columns:
        channel_avg = df.groupby('channel_id')['video_view_count'].transform('mean')
        df['channel_avg_views'] = channel_avg.fillna(df['video_view_count'].mean())
        
        df['relative_to_channel_avg'] = (
            df['video_view_count'] / df['channel_avg_views'].replace(0, 1)
        ).clip(0, 10)
    else:
        df['channel_avg_views'] = df['video_view_count'].mean()
        df['relative_to_channel_avg'] = 1.0
    
    return df[['subscriber_rank', 'is_large_channel', 'is_medium_channel',
               'log_subscriber_count', 'channel_video_count', 
               'log_channel_video_count', 'channel_avg_views',
               'relative_to_channel_avg']]

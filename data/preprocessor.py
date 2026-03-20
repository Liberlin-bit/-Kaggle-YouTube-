import pandas as pd
import numpy as np
import re


class DataPreprocessor:
    def __init__(self):
        self.required_fields = [
            'video_view_count', 'video_like_count', 
            'video_title', 'video_category_id'
        ]
    
    def clean_data(self, df):
        df = df.copy()
        
        df = self._handle_missing_values(df)
        df = self._parse_duration(df)
        df = self._parse_datetime(df)
        df = self._clean_numeric_fields(df)
        df = self._filter_valid_rows(df)
        
        return df
    
    def _handle_missing_values(self, df):
        for field in self.required_fields:
            if field in df.columns:
                df = df.dropna(subset=[field])
        
        if 'video_comment_count' in df.columns:
            df['video_comment_count'] = df['video_comment_count'].fillna(0)
        
        if 'video_description' in df.columns:
            df['video_description'] = df['video_description'].fillna('')
        
        if 'video_tags' in df.columns:
            df['video_tags'] = df['video_tags'].fillna('')
        
        if 'channel_subscriber_count' in df.columns:
            df['channel_subscriber_count'] = df['channel_subscriber_count'].fillna(
                df['channel_subscriber_count'].median()
            )
        
        print(f"[Preprocessor] After missing value handling: {len(df)} rows")
        return df
    
    def _parse_duration(self, df):
        if 'video_duration' in df.columns:
            df['video_duration_seconds'] = df['video_duration'].apply(
                self._parse_iso_duration
            )
        elif 'video_duration_seconds' not in df.columns:
            df['video_duration_seconds'] = df.get('video_duration_seconds', 300)
        
        df['video_duration_seconds'] = df['video_duration_seconds'].fillna(300)
        return df
    
    def _parse_iso_duration(self, duration_str):
        if pd.isna(duration_str) or duration_str == '' or duration_str == '0':
            return 300
        
        hours, minutes, seconds = 0, 0, 0
        
        h_match = re.search(r'(\d+)H', str(duration_str))
        m_match = re.search(r'(\d+)M', str(duration_str))
        s_match = re.search(r'(\d+)S', str(duration_str))
        
        if h_match: hours = int(h_match.group(1))
        if m_match: minutes = int(m_match.group(1))
        if s_match: seconds = int(s_match.group(1))
        
        return hours * 3600 + minutes * 60 + seconds
    
    def _parse_datetime(self, df):
        datetime_fields = {
            'video_published_at': 'video_published_at_parsed',
            'video_trending_date': 'video_trending_date_parsed'
        }
        
        for source_col, target_col in datetime_fields.items():
            if source_col in df.columns:
                try:
                    df[target_col] = pd.to_datetime(df[source_col], errors='coerce')
                except Exception:
                    df[target_col] = pd.NaT
        
        df['video_published_at_parsed'] = df['video_published_at_parsed'].fillna(
            pd.Timestamp.now()
        )
        
        return df
    
    def _clean_numeric_fields(self, df):
        numeric_fields = [
            'video_view_count', 'video_like_count', 'video_comment_count',
            'video_category_id', 'channel_subscriber_count', 'channel_video_count'
        ]
        
        for field in numeric_fields:
            if field in df.columns:
                converted = pd.to_numeric(df[field], errors='coerce')
                df[field] = converted.fillna(0)  # type: ignore[return-value]
        
        return df
    
    def _filter_valid_rows(self, df):
        original_len = len(df)
        
        df = df[df['video_view_count'] > 0]
        df = df[df['video_duration_seconds'] > 0]
        df = df[df['video_duration_seconds'] < 14400]
        
        df = df[df['video_published_at_parsed'].notna()]
        
        print(f"[Preprocessor] After filtering invalid rows: {len(df)} rows "
              f"(removed {original_len - len(df)})")
        return df
    
    def get_trending_gap(self, df):
        if 'video_trending_date_parsed' in df.columns and \
           'video_published_at_parsed' in df.columns:
            gap = (df['video_trending_date_parsed'] - df['video_published_at_parsed'])
            return gap.dt.total_seconds() / (24 * 3600)
        return pd.Series([0] * len(df))

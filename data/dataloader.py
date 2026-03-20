import pandas as pd
import numpy as np


class YouTubeDataLoader:
    def __init__(self, data_path, sample_size=None, chunk_size=5000):
        self.data_path = data_path
        self.sample_size = sample_size
        self.chunk_size = chunk_size
    
    def load_data(self):
        if self.sample_size:
            return self._load_sampled_data()
        return self._load_full_data()
    
    def _load_sampled_data(self):
        chunks = []
        sampled_count = 0
        total_rows = 0
        target_size: int = int(self.sample_size)  # type: ignore[arg-type]
        
        for chunk in pd.read_csv(
            self.data_path,
            chunksize=self.chunk_size,
            low_memory=False
        ):
            total_rows = total_rows + len(chunk)
            remaining: int = target_size - sampled_count
            
            if remaining <= 0:
                break
            
            if len(chunk) <= remaining:
                chunks.append(chunk)
                sampled_count += len(chunk)
            else:
                chunks.append(chunk.sample(n=remaining, random_state=42))
                sampled_count = target_size
                break
        
        df = pd.concat(chunks, ignore_index=True)
        print(f"[DataLoader] Sampled {len(df)} rows from approximately {total_rows} total rows")
        return df
    
    def _load_full_data(self):
        print("[DataLoader] Loading full dataset...")
        df = pd.read_csv(self.data_path, low_memory=False)
        print(f"[DataLoader] Loaded {len(df)} rows")
        return df
    
    def filter_data(self, df, countries=None, min_views=0):
        original_len = len(df)
        
        if countries:
            df = df[df['video_trending_country'].isin(countries)]
        
        if min_views > 0:
            df = df[df['video_view_count'] >= min_views]
        
        print(f"[DataLoader] Filtered: {original_len} -> {len(df)} rows "
              f"(removed {original_len - len(df)})")
        return df
    
    def get_data_overview(self, df):
        return {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': {k: str(v) for k, v in df.dtypes.to_dict().items()},
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_summary': df.describe().to_dict() if len(df) > 0 else {}
        }


def generate_simulated_data(n_samples=100):
    np.random.seed(42)
    
    categories = [1, 2, 10, 15, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 43]
    countries = ['US', 'GB', 'DE', 'FR', 'CA', 'AU', 'JP', 'KR', 'MX', 'BR']
    
    data = {
        'video_id': range(1, n_samples + 1),
        'video_published_at': pd.date_range(start='2024-01-01', periods=n_samples, freq='h'),
        'video_title': [f'Sample Video {i}' for i in range(1, n_samples + 1)],
        'video_view_count': np.random.randint(1000, 10000000, n_samples),
        'video_like_count': np.random.randint(100, 500000, n_samples),
        'video_comment_count': np.random.randint(10, 50000, n_samples),
        'video_category_id': np.random.choice(categories, n_samples),
        'video_duration_seconds': np.random.randint(60, 3600, n_samples),
        'video_trending_country': np.random.choice(countries, n_samples),
        'channel_subscriber_count': np.random.randint(10000, 10000000, n_samples),
        'channel_video_count': np.random.randint(10, 1000, n_samples)
    }
    
    return pd.DataFrame(data)

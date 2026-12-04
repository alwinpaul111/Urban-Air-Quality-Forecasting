"""Hourly forecast logger for winter validation.

Each run saves (1) our model's forecast for the next 72 hours and the raw CAMS forecast, and
(2) the latest real station reading (OpenAQ). Later, evaluate_log.py compares them.

Writes: <LOG_DIR>/forecasts.csv and <LOG_DIR>/observations.csv  (LOG_DIR defaults to ./logs)
Needs OPENAQ_API_KEY in the environment for the real readings.
"""
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import CITIES, fetch_city          # noqa: E402
from src.features import make_features           # noqa: E402
from src.live import latest_pm                   # noqa: E402

HORIZONS = [0, 3, 6, 12, 24, 48, 72]            # hours ahead (0 = the model's estimate for "now")
LOG_DIR = Path(os.environ.get('LOG_DIR', 'logs'))


def append(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, mode='a', header=not path.exists(), index=False)


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path('models/meta.json').read_text())
    boosters = {p: lgb.Booster(model_file=f'models/{p}_mean.txt') for p in ('pm25', 'pm10')}
    issued = pd.Timestamp.now(tz='UTC').floor('h')
    fc_rows, obs_rows = [], []
    for city, (lat, lon) in CITIES.items():
        try:
            df = fetch_city(city)
            X = make_features(df, meta['city_codes'])
            pred = {p: np.clip(b.predict(X), 0, None) for p, b in boosters.items()}
            for h in HORIZONS:
                i = df.index.get_indexer([issued + pd.Timedelta(hours=h)])[0]
                if i < 0:
                    continue
                fc_rows.append({'issued_utc': issued, 'city': city, 'horizon_h': h, 'target_utc': df.index[i],
                                'pm25_model': round(float(pred['pm25'][i]), 2), 'pm10_model': round(float(pred['pm10'][i]), 2),
                                'pm25_cams': round(float(df['cams_pm2_5'].iloc[i]), 2), 'pm10_cams': round(float(df['cams_pm10'].iloc[i]), 2)})
        except Exception as e:
            print(f'{city}: forecast failed: {e}')
        try:
            live = latest_pm(lat, lon)
            if live:
                obs_rows.append({'hour_utc': issued, 'city': city, 'pm25': live.get('pm25'), 'pm10': live.get('pm10'),
                                 'n_pm25': live.get('pm25_n'), 'kind': live.get('kind_pm25'), 'reading_utc': live['time']})
        except Exception as e:
            print(f'{city}: observation failed: {e}')
    append(LOG_DIR / 'forecasts.csv', fc_rows)
    append(LOG_DIR / 'observations.csv', obs_rows)
    print(f'{issued}: logged {len(fc_rows)} forecast rows and {len(obs_rows)} observations')


if __name__ == '__main__':
    main()

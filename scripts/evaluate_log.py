"""Compare logged forecasts with logged real readings.

Usage:  python scripts/evaluate_log.py --dir logs
Prints MAE / RMSE / bias per pollutant and horizon for: our model, raw CAMS, our model anchored to the
latest reading (as the dashboard does), and a persistence baseline (the reading at issue time).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='logs')
    ap.add_argument('--min-obs', type=int, default=1)
    a = ap.parse_args()
    d = Path(a.dir)
    fc = pd.read_csv(d / 'forecasts.csv', parse_dates=['issued_utc', 'target_utc'])
    ob = pd.read_csv(d / 'observations.csv', parse_dates=['hour_utc'])
    for c in ('issued_utc', 'target_utc'):
        fc[c] = pd.to_datetime(fc[c], utc=True)
    ob['hour_utc'] = pd.to_datetime(ob['hour_utc'], utc=True)
    obs = ob.groupby(['city', 'hour_utc'])[['pm25', 'pm10']].mean().reset_index()

    # observation at issue time, and the model's estimate for "now", needed for anchoring and persistence
    issue_obs = obs.rename(columns={'hour_utc': 'issued_utc', 'pm25': 'i_pm25', 'pm10': 'i_pm10'})
    now_est = fc[fc.horizon_h == 0][['city', 'issued_utc', 'pm25_model', 'pm10_model']].rename(
        columns={'pm25_model': 'm0_pm25', 'pm10_model': 'm0_pm10'})
    fc = fc.merge(now_est, on=['city', 'issued_utc'], how='left').merge(issue_obs, on=['city', 'issued_utc'], how='left')
    target_obs = obs.rename(columns={'hour_utc': 'target_utc', 'pm25': 'obs_pm25', 'pm10': 'obs_pm10'})
    fc = fc.merge(target_obs, on=['city', 'target_utc'], how='inner')

    rows = []
    for p in ('pm25', 'pm10'):
        f = np.clip(fc[f'i_{p}'] / fc[f'm0_{p}'], 0.25, 4)
        fc[f'{p}_anchored'] = fc[f'{p}_model'] * (1 + (f - 1) * np.exp(-fc['horizon_h'] / 36))
        fc[f'{p}_persistence'] = fc[f'i_{p}']
        for method in ('model', 'anchored', 'cams', 'persistence'):
            col = f'{p}_{method}'
            sub = fc[fc.horizon_h > 0].dropna(subset=[col, f'obs_{p}'])
            for h, g in list(sub.groupby('horizon_h')) + [('all', sub)]:
                err = g[col] - g[f'obs_{p}']
                if len(g) >= a.min_obs:
                    rows.append({'pollutant': p, 'method': method, 'horizon_h': h, 'n': len(g), 'MAE': err.abs().mean(),
                                 'RMSE': float(np.sqrt((err ** 2).mean())), 'bias': err.mean()})
    res = pd.DataFrame(rows)
    if res.empty:
        print('No matched forecast/observation pairs yet. Let the logger run for a few days.')
        return
    res = res.round(1)
    res.to_csv(d / 'summary.csv', index=False)
    for p in ('pm25', 'pm10'):
        print(f'\n=== {p.upper()}: MAE in ug/m3 (lower is better) ===')
        print(res[res.pollutant == p].pivot(index='horizon_h', columns='method', values='MAE').to_string())
        print(f'--- {p.upper()} sample sizes ---')
        print(res[(res.pollutant == p) & (res.method == 'model')].set_index('horizon_h')['n'].to_string())
    print(f"\nObservation hours: {obs['hour_utc'].nunique()}  from {obs['hour_utc'].min()} to {obs['hour_utc'].max()}")
    print('Saved summary.csv')


if __name__ == '__main__':
    main()

"""Latest ground-station PM readings from OpenAQ (needs a free API key stored as a secret).

Uses reference-grade monitors when at least 3 are nearby (they match what aqi.in and CPCB show),
and ignores zero readings, wrong units and stale values.
"""
import os
import statistics

import pandas as pd
import requests

BASE = 'https://api.openaq.org/v3'
DEFAULT_IDS = {'pm10': 1, 'pm25': 2}
MAX_VALUE = {'pm25': 1000, 'pm10': 2000}


def _key():
    k = os.environ.get('OPENAQ_API_KEY')
    if not k:
        try:
            import streamlit as st
            k = st.secrets.get('OPENAQ_API_KEY')
        except Exception:
            k = None
    return k


def _get(path, headers, params, timeout=30):
    r = requests.get(f'{BASE}{path}', headers=headers, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json().get('results', [])


def _param_ids(headers):
    ids = dict(DEFAULT_IDS)
    try:
        for p in _get('/parameters', headers, {'limit': 200}, timeout=20):
            if p.get('name') in ids and p.get('id'):
                ids[p['name']] = p['id']
    except Exception:
        pass
    return ids


def _sensor_meta(headers, lat, lon, radius, pid):
    """sensor id -> (is reference monitor, units) for stations near the point."""
    meta = {}
    try:
        for loc in _get('/locations', headers, {'coordinates': f'{lat},{lon}', 'radius': radius,
                                                 'parameters_id': pid, 'limit': 1000}):
            for s in loc.get('sensors') or []:
                par = s.get('parameter') or {}
                if par.get('id') == pid and s.get('id') is not None:
                    meta[s['id']] = (bool(loc.get('isMonitor')), par.get('units'))
    except Exception:
        pass
    return meta


def _is_ugm3(units):
    if not units:
        return True            # unknown: assume ug/m3 (the normal unit for PM)
    u = units.lower().replace('\u00b5', 'u').replace('\u03bc', 'u')
    return u.startswith('ug')


def latest_pm(lat, lon, radius=15000, max_age_hours=6):
    """Median of the latest PM2.5 / PM10 readings near (lat, lon), or None."""
    key = _key()
    if not key:
        return None
    headers = {'X-API-Key': key}
    now = pd.Timestamp.now(tz='UTC')
    out, stamps = {}, []
    try:
        ids = _param_ids(headers)
        for name in ('pm25', 'pm10'):
            pid = ids[name]
            meta = _sensor_meta(headers, lat, lon, radius, pid)
            rows = []
            for x in _get(f'/parameters/{pid}/latest', headers,
                          {'coordinates': f'{lat},{lon}', 'radius': radius, 'limit': 1000}):
                v, t = x.get('value'), (x.get('datetime') or {}).get('utc')
                if v is None or not t or v <= 0 or v > MAX_VALUE[name]:     # zero = sensor off
                    continue
                ts = pd.Timestamp(t)
                if ts.tzinfo is None:
                    ts = ts.tz_localize('UTC')
                if (now - ts) > pd.Timedelta(hours=max_age_hours):
                    continue
                is_mon, units = meta.get(x.get('sensorsId'), (None, None))
                if not _is_ugm3(units):
                    continue
                rows.append((float(v), ts, bool(is_mon)))
            mons = [r for r in rows if r[2]]
            chosen, kind = (mons, 'reference monitors') if len(mons) >= 3 else (rows, 'all stations')
            if chosen:
                vals = [r[0] for r in chosen]
                out[name] = statistics.median(vals)
                out[f'{name}_n'] = len(vals)
                out[f'{name}_min'], out[f'{name}_max'] = min(vals), max(vals)
                out[f'kind_{name}'] = kind
                stamps.extend(r[1] for r in chosen)
    except Exception:
        return None
    if not out:
        return None
    out['time'] = max(stamps)
    return out

"""Latest ground-station PM readings from OpenAQ (needs a free API key stored as a secret).

Finds stations within the radius, prefers reference monitors (what aqi.in and CPCB show),
and ignores zero readings, wrong units and stale values. Reads each nearby location directly,
so readings from far-away stations can never leak into the average.
"""
import math
import os
import statistics

import pandas as pd
import requests

BASE = 'https://api.openaq.org/v3'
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


def _km(lat1, lon1, lat2, lon2):
    if None in (lat1, lon1, lat2, lon2):
        return None
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))


def _is_ugm3(units):
    if not units:
        return True            # unknown: assume ug/m3 (the normal unit for PM)
    u = units.lower().replace('\u00b5', 'u').replace('\u03bc', 'u')
    return u.startswith('ug')


def latest_pm(lat, lon, radius=15000, max_age_hours=6, max_locations=25):
    """Median of the latest PM2.5 / PM10 readings near (lat, lon), or None."""
    key = _key()
    if not key:
        return None
    headers = {'X-API-Key': key}
    now = pd.Timestamp.now(tz='UTC')
    try:
        cands = []
        for loc in _get('/locations', headers, {'coordinates': f'{lat},{lon}', 'radius': radius, 'limit': 1000}):
            c = loc.get('coordinates') or {}
            d = _km(lat, lon, c.get('latitude'), c.get('longitude'))
            if d is None or d > radius / 1000:
                continue
            sensors = {}
            for s in loc.get('sensors') or []:
                par = s.get('parameter') or {}
                if par.get('name') in ('pm25', 'pm10') and s.get('id') is not None and _is_ugm3(par.get('units')):
                    sensors[s['id']] = par['name']
            if sensors:
                cands.append((not loc.get('isMonitor'), d, loc.get('name') or loc['id'], loc['id'], sensors))
        cands.sort(key=lambda c: (c[0], c[1]))          # reference monitors first, then nearest
        rows = {'pm25': [], 'pm10': []}
        for not_mon, d, name, loc_id, sensors in cands[:max_locations]:
            try:
                latest = _get(f'/locations/{loc_id}/latest', headers, {'limit': 100})
            except Exception:
                continue
            for x in latest:
                pname = sensors.get(x.get('sensorsId'))
                v, t = x.get('value'), (x.get('datetime') or {}).get('utc')
                if not pname or v is None or not t or v <= 0 or v > MAX_VALUE[pname]:   # zero = sensor off
                    continue
                ts = pd.Timestamp(t)
                if ts.tzinfo is None:
                    ts = ts.tz_localize('UTC')
                if (now - ts) > pd.Timedelta(hours=max_age_hours):
                    continue
                rows[pname].append({'station': str(name), 'monitor': not not_mon, 'km': round(d, 1),
                                    'value': float(v), 'ts': ts})
    except Exception:
        return None
    out, stamps, details = {}, [], []
    for p, rs in rows.items():
        mons = [r for r in rs if r['monitor']]
        chosen, kind = (mons, 'reference monitors') if len(mons) >= 3 else (rs, 'all stations')
        if chosen:
            vals = [r['value'] for r in chosen]
            out[p] = statistics.median(vals)
            out[f'{p}_n'] = len(vals)
            out[f'{p}_min'], out[f'{p}_max'] = min(vals), max(vals)
            out[f'kind_{p}'] = kind
            stamps.extend(r['ts'] for r in chosen)
            for r in chosen[:15]:
                details.append({'Pollutant': p.upper().replace('PM25', 'PM2.5'), 'Station': r['station'], 'Value': round(r['value'], 1),
                                'km away': r['km'], 'Reference monitor': r['monitor'],
                                'Minutes old': int((now - r['ts']).total_seconds() // 60)})
    if not out:
        return None
    out['time'] = max(stamps)
    out['details'] = details
    return out

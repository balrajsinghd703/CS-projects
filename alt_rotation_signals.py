import os
import sys
import math
import time
import json
import argparse
from typing import Dict, Any, List, Tuple

import requests
import pandas as pd

CMC_GLOBAL_URL = "https://pro-api.coinmarketcap.com/v1/global-metrics/quotes/latest"
CMC_LISTINGS_URL = "https://pro-api.coinmarketcap.com/v1/cryptocurrency/listings/latest"
HEADERS_TEMPLATE = {"Accepts": "application/json", "X-CMC_PRO_API_KEY": None}

# You can expand this set if you want a broader "stablecoin float" measure.
STABLECOINS = {"USDT", "USDC", "DAI", "TUSD", "FDUSD", "USDP"}

def cmc_request(url: str, api_key: str, params: Dict[str, Any] = None, retries: int = 3, backoff: float = 1.5):
    headers = dict(HEADERS_TEMPLATE)
    headers["X-CMC_PRO_API_KEY"] = api_key

    params = params or {}
    for attempt in range(retries):
        resp = requests.get(url, headers=headers, params=params, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        # Handle rate limits or transient errors with simple backoff
        if attempt < retries - 1 and resp.status_code in (429, 500, 502, 503, 504):
            sleep_for = backoff ** (attempt + 1)
            time.sleep(sleep_for)
            continue
        # If here, either last attempt or non-retryable code
        try:
            payload = resp.json()
        except Exception:
            payload = {"error": resp.text}
        raise RuntimeError(f"CMC API error {resp.status_code}: {payload}")

def get_global_metrics(api_key: str) -> Dict[str, Any]:
    data = cmc_request(CMC_GLOBAL_URL, api_key)
    return data.get("data", {})

def get_listings(api_key: str, limit: int = 500, convert: str = "USD") -> List[Dict[str, Any]]:
    params = {
        "start": 1,
        "limit": limit,
        "convert": convert,
        "sort": "market_cap",
        "sort_dir": "desc"
    }
    data = cmc_request(CMC_LISTINGS_URL, api_key, params=params)
    return data.get("data", [])

def as_df(listings: List[Dict[str, Any]], convert: str = "USD") -> pd.DataFrame:
    rows = []
    for item in listings:
        q = item.get("quote", {}).get(convert, {})
        rows.append({
            "id": item.get("id"),
            "name": item.get("name"),
            "symbol": item.get("symbol"),
            "slug": item.get("slug"),
            "cmc_rank": item.get("cmc_rank"),
            "market_cap": q.get("market_cap"),
            "price": q.get("price"),
            "volume_24h": q.get("volume_24h"),
            "percent_change_1h": q.get("percent_change_1h"),
            "percent_change_24h": q.get("percent_change_24h"),
            "percent_change_7d": q.get("percent_change_7d"),
            "percent_change_30d": q.get("percent_change_30d"),
            "percent_change_60d": q.get("percent_change_60d"),
            "percent_change_90d": q.get("percent_change_90d"),
            "circulating_supply": item.get("circulating_supply"),
            "total_supply": item.get("total_supply"),
        })
    df = pd.DataFrame(rows)
    return df

def compute_eth_btc_ratio(df: pd.DataFrame) -> Tuple[float, float, float]:
    """Return (eth_btc_ratio_now, eth_30d_pct, btc_30d_pct)."""
    eth = df[df["symbol"] == "ETH"].head(1)
    btc = df[df["symbol"] == "BTC"].head(1)
    if eth.empty or btc.empty:
        raise ValueError("ETH or BTC not present in listing response. Increase --limit.")
    eth_price = float(eth["price"].iloc[0])
    btc_price = float(btc["price"].iloc[0])
    ratio = eth_price / btc_price if btc_price else math.nan
    eth_30d = float(eth["percent_change_30d"].iloc[0] or 0.0)
    btc_30d = float(btc["percent_change_30d"].iloc[0] or 0.0)
    return ratio, eth_30d, btc_30d

def estimate_alt_mcap_30d_change(df: pd.DataFrame, top_n_exclude: int = 10) -> Tuple[float, float]:
    """
    Returns: (alt_mcap_now, alt_mcap_change_30d_pct_est)
    We estimate 30d-ago market cap per coin using percent_change_30d.
    Only considers coins ranked > top_n_exclude.
    """
    alts = df[df["cmc_rank"] > top_n_exclude].copy()
    alts = alts[alts["market_cap"].notna() & alts["percent_change_30d"].notna()]
    if alts.empty:
        return 0.0, 0.0

    # Estimate market cap 30 days ago: mc_then = mc_now / (1 + pct/100)
    mc_now = alts["market_cap"].sum()
    ratio_then = (1.0 + alts["percent_change_30d"] / 100.0).replace(0, math.nan)
    mc_then = (alts["market_cap"] / ratio_then).sum(skipna=True)
    change_pct = ((mc_now - mc_then) / mc_then) * 100.0 if mc_then and mc_then > 0 else 0.0
    return float(mc_now), float(change_pct)

def compute_breadth(df: pd.DataFrame, top_n_exclude: int = 10, benchmark: str = "ETH") -> Dict[str, float]:
    """
    Breadth metrics based on 30d performance.
    - pct_positive_30d: % of alts with positive 30d return
    - pct_outperform_benchmark: % of alts beating benchmark's 30d return
    """
    bench_row = df[df["symbol"] == benchmark].head(1)
    bench_30d = float(bench_row["percent_change_30d"].iloc[0] or 0.0) if not bench_row.empty else 0.0

    alts = df[df["cmc_rank"] > top_n_exclude].copy()
    alts = alts[alts["percent_change_30d"].notna()]
    n = len(alts)
    if n == 0:
        return {"pct_positive_30d": 0.0, "pct_outperform_benchmark": 0.0, "n": 0}

    pct_positive = float((alts["percent_change_30d"] > 0).sum()) / n * 100.0
    pct_outperf = float((alts["percent_change_30d"] > bench_30d).sum()) / n * 100.0
    return {"pct_positive_30d": pct_positive, "pct_outperform_benchmark": pct_outperf, "n": float(n)}

def compute_stablecoin_float_change(df: pd.DataFrame) -> float:
    """
    Approximate 30d change in stablecoin float (market cap) using a set of well-known stables.
    Weighted by market cap.
    """
    stables = df[df["symbol"].isin(STABLECOINS)].copy()
    stables = stables[stables["market_cap"].notna() & stables["percent_change_30d"].notna()]
    if stables.empty:
        return 0.0
    mc = stables["market_cap"].sum()
    # Weighted average of 30d change by market cap
    w_change = (stables["market_cap"] * stables["percent_change_30d"]).sum() / mc
    return float(w_change)

def get_btc_dominance(global_metrics: Dict[str, Any]) -> float:
    # CMC returns e.g. {"data": {"btc_dominance": 52.3, ...}}
    try:
        return float(global_metrics.get("btc_dominance", 0.0))
    except Exception:
        return 0.0

def make_decision(
    eth_vs_btc_30d_beats: bool,
    btc_dominance: float,
    alt_mcap_30d_change_pct: float,
    breadth_positive_pct: float,
    stablecoin_float_30d_change: float,
    thresholds: Dict[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    """
    A simple rules engine that returns 'ROTATE' / 'HOLD' / 'DERISK'
    based on five signals. Tweak thresholds to your taste.
    """
    score = 0
    reasons = []

    # 1) ETH outperforms BTC over 30d
    if eth_vs_btc_30d_beats:
        score += 1
        reasons.append("ETH 30d > BTC 30d")

    # 2) BTC dominance below threshold (proxy for rotation appetite)
    if btc_dominance < thresholds["btc_dominance_max"]:
        score += 1
        reasons.append(f"BTC.D {btc_dominance:.1f}% < {thresholds['btc_dominance_max']}%")

    # 3) Alt mcap rising (breadth + flows)
    if alt_mcap_30d_change_pct >= thresholds["alt_mcap_30d_min"]:
        score += 1
        reasons.append(f"TOTAL2 (est) 30d change {alt_mcap_30d_change_pct:.1f}% ≥ {thresholds['alt_mcap_30d_min']}%")

    # 4) Breadth: share of alts green on 30d
    if breadth_positive_pct >= thresholds["breadth_positive_min"]:
        score += 1
        reasons.append(f"Breadth {breadth_positive_pct:.1f}% ≥ {thresholds['breadth_positive_min']}%")

    # 5) Stablecoin float expanding
    if stablecoin_float_30d_change >= thresholds["stable_float_30d_min"]:
        score += 1
        reasons.append(f"Stable float 30d {stablecoin_float_30d_change:.1f}% ≥ {thresholds['stable_float_30d_min']}%")

    if score >= 4:
        action = "ROTATE"
    elif score >= 2:
        action = "HOLD"
    else:
        action = "DERISK"

    return action, {"score": score, "reasons": reasons}

def build_ranked_alt_table(
    df: pd.DataFrame,
    eth_30d: float,
    top_n_exclude: int,
    topn_output: int
) -> pd.DataFrame:
    """
    Create a table of alts (outside top N) ranked by 30d relative strength vs ETH.
    """
    alts = df[df["cmc_rank"] > top_n_exclude].copy()
    alts = alts[alts["percent_change_30d"].notna() & alts["market_cap"].notna()]
    if alts.empty:
        return pd.DataFrame()

    alts["rs_30d_vs_eth"] = alts["percent_change_30d"] - eth_30d
    alts = alts.sort_values(["rs_30d_vs_eth", "market_cap"], ascending=[False, False])

    cols = [
        "cmc_rank", "symbol", "name", "price", "market_cap", "percent_change_30d",
        "percent_change_7d", "percent_change_24h", "rs_30d_vs_eth", "volume_24h"
    ]
    alts = alts[cols].head(topn_output).reset_index(drop=True)
    return alts

def run(api_key: str, limit: int, top_n_exclude: int, topn_output: int, convert: str, thresholds_path: str, save_csv: str):
    # Load thresholds (or defaults)
    defaults = {
        "btc_dominance_max": 60.0,
        "alt_mcap_30d_min": 5.0,
        "breadth_positive_min": 60.0,
        "stable_float_30d_min": 2.0
    }
    if thresholds_path and os.path.isfile(thresholds_path):
        with open(thresholds_path, "r") as f:
            loaded = json.load(f)
        defaults.update(loaded)

    # Fetch data
    global_metrics = get_global_metrics(api_key)
    listings = get_listings(api_key, limit=limit, convert=convert)
    df = as_df(listings, convert=convert)

    # Core metrics
    eth_btc_ratio, eth_30d, btc_30d = compute_eth_btc_ratio(df)
    eth_vs_btc_30d_beats = eth_30d > btc_30d
    btc_dominance = get_btc_dominance(global_metrics)
    alt_mcap_now, alt_mcap_30d_change_pct = estimate_alt_mcap_30d_change(df, top_n_exclude=top_n_exclude)
    breadth = compute_breadth(df, top_n_exclude=top_n_exclude, benchmark="ETH")
    stable_float_change = compute_stablecoin_float_change(df)

    # Decision
    action, detail = make_decision(
        eth_vs_btc_30d_beats=eth_vs_btc_30d_beats,
        btc_dominance=btc_dominance,
        alt_mcap_30d_change_pct=alt_mcap_30d_change_pct,
        breadth_positive_pct=breadth["pct_positive_30d"],
        stablecoin_float_30d_change=stable_float_change,
        thresholds=defaults,
    )

    # Ranked alt list
    alt_table = build_ranked_alt_table(df, eth_30d=eth_30d, top_n_exclude=top_n_exclude, topn_output=topn_output)

    # Console summary
    print("="*72)
    print(" ALT ROTATION DASHBOARD (ETH -> Alts) ")
    print("="*72)
    print(f"ETH/BTC ratio         : {eth_btc_ratio:.6f}")
    print(f"ETH 30d %             : {eth_30d:.2f}%")
    print(f"BTC 30d %             : {btc_30d:.2f}%  (ETH > BTC? {eth_vs_btc_30d_beats})")
    print(f"BTC Dominance         : {btc_dominance:.2f}%")
    print(f"TOTAL2 est 30d change : {alt_mcap_30d_change_pct:.2f}%  (Now: ${alt_mcap_now:,.0f})")
    print(f"Breadth (30d>0)       : {breadth['pct_positive_30d']:.1f}% of {int(breadth['n'])} alts")
    print(f"Outperf ETH (30d)     : {breadth['pct_outperform_benchmark']:.1f}%")
    print(f"Stable float 30d      : {stable_float_change:.2f}% (USDT/USDC/DAI/TUSD/FDUSD/USDP)")
    print("-"*72)
    print(f"DECISION: {action}  | score {detail['score']}/5")
    for r in detail["reasons"]:
        print(f"  + {r}")
    print("-"*72)
    print(f"Top {len(alt_table)} alts by 30d Relative Strength vs ETH (outside top {top_n_exclude})")
    if not alt_table.empty:
        print(alt_table.to_string(index=False))
    else:
        print("No data.")
    print("="*72)

    # Save CSV
    if save_csv:
        alt_table.to_csv(save_csv, index=False)
        print(f"\nSaved ranked alt report to: {save_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Alt Rotation Signals using CoinMarketCap API")
    parser.add_argument("--api-key", type=str, default=os.getenv("CMC_API_KEY"), help="Your CMC API key or set env var CMC_API_KEY")
    parser.add_argument("--limit", type=int, default=500, help="Number of listings to fetch (max 500 for many plans)")
    parser.add_argument("--topn", type=int, default=50, help="How many alts to display in the ranked output")
    parser.add_argument("--exclude-top", type=int, default=10, help="Exclude the top-N coins by mcap from 'alts' universe")
    parser.add_argument("--convert", type=str, default="USD", help="Fiat for conversion (USD recommended)")
    parser.add_argument("--thresholds", type=str, default="", help="Optional JSON file with threshold overrides")
    parser.add_argument("--save-csv", type=str, default="alt_rotation_report.csv", help="Path to save the alt ranking CSV")
    args = parser.parse_args()

    if not args.api_key:
        print("ERROR: No API key provided. Set CMC_API_KEY or pass --api-key.", file=sys.stderr)
        sys.exit(1)

    run(
        api_key=args.api_key,
        limit=args.limit,
        top_n_exclude=args.exclude_top,
        topn_output=args.topn,
        convert=args.convert,
        thresholds_path=args.thresholds,
        save_csv=args.save_csv
    )

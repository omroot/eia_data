"""Download all historical EIA inventory data (oil & natural gas) via EIA API v2."""

import argparse
import os
import time
from datetime import datetime, timedelta

import pandas as pd
import requests

BASE_URL = "https://api.eia.gov/v2"
PAGE_SIZE = 5000
MAX_RETRIES = 3
BACKOFF_SECONDS = 2

PETROLEUM_ROUTES = {
    "wstk": "Weekly Stocks",
    "typ": "Stocks by Type",
    "st": "Stocks by State",
    "cu": "Crude Oil at Tank Farms & Pipelines",
    "ref": "Refinery Stocks",
    "gp": "Natural Gas Plant Stocks",
    "ts": "Motor Gasoline, Distillate, Residual, Propane",
}

NATURAL_GAS_ROUTES = {
    "wkly": "Weekly Working Gas in Underground Storage",
    "sum": "Underground NG Storage by All Operators",
    "type": "Underground NG Storage by Storage Type",
    "lng": "LNG Additions/Withdrawals from Storage",
    "cap": "Underground NG Storage Capacity",
}


def load_api_key(path="eia_api_key_info"):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("EIA_API_KEY="):
                return line.split("=", 1)[1]
    raise ValueError(f"Could not find EIA_API_KEY in {path}")


def get_latest_date(csv_path):
    """Return the max period date from an existing CSV, or None if it doesn't exist."""
    if not os.path.isfile(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path, usecols=["period"])
        if df.empty:
            return None
        return str(df["period"].max())
    except Exception:
        return None


def merge_data(existing_path, new_df, dedup_cols=("period", "series")):
    """Merge new data into an existing CSV, deduplicating on dedup_cols."""
    dedup_cols = list(dedup_cols)
    if os.path.isfile(existing_path):
        existing_df = pd.read_csv(existing_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    # Keep last occurrence so fresh data overwrites stale data
    has_dedup_cols = all(c in combined.columns for c in dedup_cols)
    if has_dedup_cols:
        combined = combined.drop_duplicates(subset=dedup_cols, keep="last")

    if "period" in combined.columns:
        combined = combined.sort_values("period").reset_index(drop=True)

    combined.to_csv(existing_path, index=False)
    return combined


def fetch_eia_data(route, api_key, start_date=None):
    """Fetch data from an EIA API v2 route with automatic pagination.

    If start_date is provided (YYYY-MM-DD), only data from that date onwards
    is fetched.
    """
    url = f"{BASE_URL}/{route}/data/"
    all_rows = []
    offset = 0
    total = None

    while True:
        params = {
            "api_key": api_key,
            "data[0]": "value",
            "length": PAGE_SIZE,
            "offset": offset,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
        }
        if start_date is not None:
            params["start"] = start_date

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = requests.get(url, params=params, timeout=60)
                resp.raise_for_status()
                body = resp.json()
                break
            except (requests.RequestException, ValueError) as e:
                if attempt == MAX_RETRIES:
                    raise RuntimeError(
                        f"Failed to fetch {route} after {MAX_RETRIES} attempts: {e}"
                    ) from e
                wait = BACKOFF_SECONDS * attempt
                print(f"  Retry {attempt}/{MAX_RETRIES} for {route} (waiting {wait}s): {e}", flush=True)
                time.sleep(wait)

        response = body.get("response", {})
        if total is None:
            total = int(response.get("total", 0))
            if total == 0:
                print(f"  No data found for {route}", flush=True)
                return pd.DataFrame()

        rows = response.get("data", [])
        all_rows.extend(rows)

        fetched = len(all_rows)
        print(f"  Fetched {fetched}/{total} rows...", flush=True)

        offset += PAGE_SIZE
        if offset >= total:
            break

    df = pd.DataFrame(all_rows)
    if "period" in df.columns:
        df = df.sort_values("period").reset_index(drop=True)
    return df


def download_routes(routes, api_prefix, api_key, output_dir, update=False, revision_weeks=4):
    """Download a set of sub-routes and save each as CSV.

    If update=True, only fetches data from (latest_date - revision_weeks) onwards
    and merges into the existing CSV.
    """
    os.makedirs(output_dir, exist_ok=True)

    for code, name in routes.items():
        route = f"{api_prefix}/{code}"
        out_path = os.path.join(output_dir, f"{code}.csv")

        start_date = None
        if update:
            latest = get_latest_date(out_path)
            if latest is not None:
                latest_dt = None
                for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
                    try:
                        latest_dt = datetime.strptime(latest, fmt)
                        break
                    except ValueError:
                        continue
                if latest_dt is not None:
                    start_dt = latest_dt - timedelta(weeks=revision_weeks)
                    start_date = start_dt.strftime("%Y-%m-%d")
                    print(f"\n[{route}] {name} (incremental from {start_date})", flush=True)
                else:
                    print(f"\n[{route}] {name} (skipping — could not parse latest date '{latest}')", flush=True)
                    continue
            else:
                print(f"\n[{route}] {name} (full — no existing data)", flush=True)
        else:
            print(f"\n[{route}] {name}", flush=True)

        try:
            df = fetch_eia_data(route, api_key, start_date=start_date)
            if df.empty:
                continue

            if update and os.path.isfile(out_path):
                merged = merge_data(out_path, df)
                print(f"  Merged {len(df)} new rows → {len(merged)} total rows in {out_path}", flush=True)
            else:
                df.to_csv(out_path, index=False)
                print(f"  Saved {len(df)} rows to {out_path}", flush=True)
        except Exception as e:
            print(f"  ERROR downloading {route}: {e}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download EIA inventory data (petroleum & natural gas)."
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Incremental update: fetch only recent data and merge into existing CSVs.",
    )
    parser.add_argument(
        "--revision-weeks",
        type=int,
        default=4,
        help="Number of weeks to re-fetch for revision coverage (default: 4).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    api_key = load_api_key(os.path.join(script_dir, "eia_api_key_info"))
    data_dir = os.path.join(script_dir, "data")

    mode = "incremental update" if args.update else "full download"
    print("=" * 60)
    print(f"EIA Inventory Data Download ({mode})")
    print("=" * 60)

    print("\n--- Petroleum Stocks ---")
    download_routes(
        PETROLEUM_ROUTES,
        "petroleum/stoc",
        api_key,
        os.path.join(data_dir, "petroleum_stocks"),
        update=args.update,
        revision_weeks=args.revision_weeks,
    )

    print("\n--- Natural Gas Storage ---")
    download_routes(
        NATURAL_GAS_ROUTES,
        "natural-gas/stor",
        api_key,
        os.path.join(data_dir, "natural_gas_storage"),
        update=args.update,
        revision_weeks=args.revision_weeks,
    )

    print("\n" + "=" * 60)
    print("Download complete. Files saved to:", data_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()

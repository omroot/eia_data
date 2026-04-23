"""Download EIA petroleum supply & demand data across crude and products for all PADDs.

Covers the full supply/demand balance: production, refinery I/O, imports, exports,
inter-PADD movements, product supplied (demand proxy), and refinery utilization.
Both weekly and monthly frequencies are fetched where available.

Usage:
    # Full download of all routes
    python download_eia_supply_demand.py

    # Incremental update (merge recent data into existing CSVs)
    python download_eia_supply_demand.py --update

    # Download only weekly or monthly data
    python download_eia_supply_demand.py --frequency weekly
    python download_eia_supply_demand.py --frequency monthly
"""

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

# ---------------------------------------------------------------------------
# Route definitions — grouped by supply/demand category
# ---------------------------------------------------------------------------

# Monthly supply & disposition (the master S&D table)
SUPPLY_DISPOSITION_MONTHLY: dict[str, str] = {
    "snd": "Supply and Disposition (all products, all PADDs)",
    "crdsnd": "Crude Oil Supply and Disposition",
}

# Weekly supply & disposition
SUPPLY_DISPOSITION_WEEKLY: dict[str, str] = {
    "sndw": "Weekly Supply and Disposition Estimates",
}

# Imports, exports, and inter-PADD movements (monthly)
MOVEMENTS_MONTHLY: dict[str, str] = {
    "ptb": "Movements by Pipeline, Tanker, Barge & Rail between PADDs",
    "imp": "Imports by Area of Entry",
    "exp": "Exports",
    "netr": "Net Receipts by Pipeline, Tanker, Barge & Rail between PADDs",
}

# Imports and exports (weekly)
MOVEMENTS_WEEKLY: dict[str, str] = {
    "wkly": "Weekly Imports and Exports",
}

# Consumption / product supplied (monthly)
CONSUMPTION_MONTHLY: dict[str, str] = {
    "psup": "Product Supplied (demand proxy)",
}

# Consumption / product supplied (weekly)
CONSUMPTION_WEEKLY: dict[str, str] = {
    "wpsup": "Weekly Product Supplied",
}

# Refining and processing (monthly)
REFINING_MONTHLY: dict[str, str] = {
    "unc": "Refinery Utilization and Capacity",
    "inpt": "Refinery and Blender Net Input",
    "refp": "Refinery and Blender Net Production",
}

# Refining and processing (weekly)
REFINING_WEEKLY: dict[str, str] = {
    "wiup": "Weekly Refinery Inputs and Utilization",
    "wprodrb": "Weekly Refiner and Blender Net Production",
}

# All route groups with their API prefix, output subdirectory, and frequency tag
ROUTE_GROUPS: list[dict] = [
    # Supply & Disposition
    {"routes": SUPPLY_DISPOSITION_MONTHLY, "prefix": "petroleum/sum", "subdir": "supply_disposition", "freq": "monthly"},
    {"routes": SUPPLY_DISPOSITION_WEEKLY, "prefix": "petroleum/sum", "subdir": "supply_disposition", "freq": "weekly"},
    # Movements
    {"routes": MOVEMENTS_MONTHLY, "prefix": "petroleum/move", "subdir": "movements", "freq": "monthly"},
    {"routes": MOVEMENTS_WEEKLY, "prefix": "petroleum/move", "subdir": "movements", "freq": "weekly"},
    # Consumption
    {"routes": CONSUMPTION_MONTHLY, "prefix": "petroleum/cons", "subdir": "consumption", "freq": "monthly"},
    {"routes": CONSUMPTION_WEEKLY, "prefix": "petroleum/cons", "subdir": "consumption", "freq": "weekly"},
    # Refining
    {"routes": REFINING_MONTHLY, "prefix": "petroleum/pnp", "subdir": "refining", "freq": "monthly"},
    {"routes": REFINING_WEEKLY, "prefix": "petroleum/pnp", "subdir": "refining", "freq": "weekly"},
]


# ---------------------------------------------------------------------------
# Shared helpers (same logic as download_eia_inventories.py)
# ---------------------------------------------------------------------------

def load_api_key(path: str = "eia_api_key_info") -> str:
    """Read the EIA API key from a key file containing ``EIA_API_KEY=<key>``."""
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("EIA_API_KEY="):
                return line.split("=", 1)[1]
    raise ValueError(f"Could not find EIA_API_KEY in {path}")


def get_latest_date(csv_path: str) -> str | None:
    """Return the maximum ``period`` value from an existing CSV, or ``None``."""
    if not os.path.isfile(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path, usecols=["period"])
        if df.empty:
            return None
        return str(df["period"].max())
    except Exception:
        return None


def merge_data(
    existing_path: str,
    new_df: pd.DataFrame,
    dedup_cols: tuple[str, ...] = ("period", "series"),
) -> pd.DataFrame:
    """Merge new rows into an existing CSV, deduplicating on *dedup_cols*."""
    dedup_list = list(dedup_cols)
    if os.path.isfile(existing_path):
        existing_df = pd.read_csv(existing_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    has_dedup_cols = all(c in combined.columns for c in dedup_list)
    if has_dedup_cols:
        combined = combined.drop_duplicates(subset=dedup_list, keep="last")

    if "period" in combined.columns:
        combined = combined.sort_values("period").reset_index(drop=True)

    combined.to_csv(existing_path, index=False)
    return combined


def fetch_eia_data(
    route: str,
    api_key: str,
    start_date: str | None = None,
) -> pd.DataFrame:
    """Fetch all rows from an EIA API v2 route with automatic pagination and retry."""
    url = f"{BASE_URL}/{route}/data/"
    all_rows: list[dict] = []
    offset = 0
    total: int | None = None

    while True:
        params: dict[str, str | int] = {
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


def download_routes(
    routes: dict[str, str],
    api_prefix: str,
    api_key: str,
    output_dir: str,
    update: bool = False,
    revision_weeks: int = 4,
) -> None:
    """Download a set of sub-routes and save each as CSV."""
    os.makedirs(output_dir, exist_ok=True)

    for code, name in routes.items():
        route = f"{api_prefix}/{code}"
        out_path = os.path.join(output_dir, f"{code}.csv")

        start_date: str | None = None
        if update:
            latest = get_latest_date(out_path)
            if latest is not None:
                latest_dt: datetime | None = None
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Download EIA petroleum supply & demand data across crude, products, and all PADDs.",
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
    parser.add_argument(
        "--frequency",
        choices=["weekly", "monthly", "all"],
        default="all",
        help="Download only weekly or monthly data, or both (default: all).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point: parse arguments and download all supply/demand data."""
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    api_key = load_api_key(os.path.join(script_dir, "eia_api_key_info"))
    data_dir = os.path.join(script_dir, "data", "supply_demand")

    mode = "incremental update" if args.update else "full download"
    print("=" * 60)
    print(f"EIA Supply & Demand Data Download ({mode})")
    print(f"Frequency: {args.frequency}")
    print("=" * 60)

    for group in ROUTE_GROUPS:
        if args.frequency != "all" and group["freq"] != args.frequency:
            continue

        label = f"{group['subdir']} ({group['freq']})"
        print(f"\n--- {label} ---")

        output_dir = os.path.join(data_dir, group["subdir"])
        download_routes(
            group["routes"],
            group["prefix"],
            api_key,
            output_dir,
            update=args.update,
            revision_weeks=args.revision_weeks,
        )

    print("\n" + "=" * 60)
    print("Download complete. Files saved to:", data_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()

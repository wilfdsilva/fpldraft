import datetime
from zoneinfo import ZoneInfo
import concurrent.futures

import requests
import pandas as pd

LEAGUE_DETAILS_URL = "https://draft.premierleague.com/api/league/{}/details"
ENTRY_HISTORY_URL = "https://draft.premierleague.com/api/entry/{}/history"

# Prize distribution structure
WEEKLY_PRIZE_MAP = {1: 200, 2: 150, 3: 100, 4: 50}
MOTM_PRIZE = 200
SEASON_1ST_PRIZE = 1000
SEASON_2ND_PRIZE = 500

IST = ZoneInfo("Asia/Kolkata")

# TIEBREAKER RULE:
# If two or more managers are tied on points for a Gameweek (GW) award, or tied
# on total points for the Monthly Manager (MOTM) award, the tie is broken by
# whoever has the higher season-to-date cumulative points total. There is no
# prize split. If both points and cumulative total are still tied, a single
# winner is chosen alphabetically so the prize is never divided.

GW_MONTH_MAPPING = {
    "August": list(range(1, 3)), "September": list(range(3, 6)),
    "October": list(range(6, 10)), "November": list(range(10, 13)),
    "December": list(range(13, 19)), "January": list(range(19, 24)),
    "February": list(range(24, 28)), "March": list(range(28, 31)),
    "April": list(range(31, 34)), "May": list(range(34, 39))
}


def get_current_motm_month():
    """Calendar month name (matching GW_MONTH_MAPPING keys) for today in IST,
    or None if outside the season's mapped months."""
    month_name = datetime.datetime.now(IST).strftime("%B")
    return month_name if month_name in GW_MONTH_MAPPING else None


# ==========================================
# DATA FETCHING
# ==========================================
def fetch_league_df(league_id: str):
    """Fetches league managers and full Gameweek history concurrently.
    Returns (DataFrame, None) on success or (None, error_message) on failure."""
    try:
        with requests.Session() as session:
            res = session.get(LEAGUE_DETAILS_URL.format(league_id), timeout=30)
            if res.status_code != 200:
                return None, f"Failed to retrieve league details (Status code: {res.status_code})"

            league_data = res.json()
            entries = league_data.get("league_entries", [])
            if not entries:
                return None, "No teams found in this league."

            def fetch_entry(entry):
                entry_id = entry["entry_id"]
                manager_name = entry["player_first_name"]
                team_name = entry["entry_name"]

                records = []
                hist_res = session.get(ENTRY_HISTORY_URL.format(entry_id), timeout=30)
                if hist_res.status_code == 200:
                    history = hist_res.json().get("history", [])
                    for gw in history:
                        records.append({
                            "entry_id": entry_id,
                            "Teams": manager_name,
                            "Team Name": team_name,
                            "GW": gw["event"],
                            "Points": gw["points"]
                        })
                return records

            all_records = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(20, max(1, len(entries)))) as executor:
                for result in executor.map(fetch_entry, entries):
                    all_records.extend(result)

        if not all_records:
            return None, "No history records retrieved."

        return pd.DataFrame(all_records), None
    except Exception as e:
        return None, str(e)


def prepare(raw_df: pd.DataFrame):
    """Keeps only Gameweeks where someone actually scored.
    Returns (filtered_df, max_played_gw)."""
    gw_sums = raw_df.groupby("GW")["Points"].sum()
    raw_df = raw_df[raw_df["GW"].isin(gw_sums[gw_sums > 0].index)]
    max_gw = int(raw_df["GW"].max()) if not raw_df.empty else 0
    return raw_df, max_gw


# ==========================================
# TIEBREAK HELPERS
# ==========================================
def _cumulative_points_table(raw_df: pd.DataFrame, max_played_gw: int, managers: list) -> pd.DataFrame:
    """Manager x GW table of season-to-date cumulative points (tiebreaker source)."""
    if not managers or max_played_gw <= 0:
        return pd.DataFrame(index=managers, columns=range(1, max(max_played_gw, 0) + 1)).fillna(0).astype(int)

    pivot = (
        raw_df.pivot(index="Teams", columns="GW", values="Points")
        .reindex(index=managers, columns=range(1, max_played_gw + 1))
        .fillna(0)
    )
    return pivot.cumsum(axis=1)


def _resolve_single_winner(score_series: pd.Series, cum_table: pd.DataFrame, tiebreak_gw):
    """Resolves one winner: highest points, then higher cumulative total through
    tiebreak_gw, then alphabetical. Returns (winner, winning_points, tie_was_broken)."""
    if score_series is None or score_series.empty:
        return None, None, False

    top_pts = score_series.max()
    candidates = score_series[score_series == top_pts].index.tolist()
    tie_broken = False

    if len(candidates) > 1 and tiebreak_gw is not None and tiebreak_gw in cum_table.columns:
        cum_scores = {
            w: (cum_table.loc[w, tiebreak_gw] if w in cum_table.index else 0)
            for w in candidates
        }
        top_cum = max(cum_scores.values())
        narrowed = [w for w, v in cum_scores.items() if v == top_cum]
        if len(narrowed) < len(candidates):
            candidates = narrowed
            tie_broken = True

    if len(candidates) > 1:
        candidates = [sorted(candidates)[0]]
        tie_broken = True

    return candidates[0], top_pts, tie_broken


# ==========================================
# DERIVED TABLES
# ==========================================
def build_dashboard_tables(raw_df: pd.DataFrame, max_played_gw: int):
    all_gw_cols = [f"GW{i}" for i in range(1, 39)]
    all_managers = sorted(raw_df["Teams"].unique()) if not raw_df.empty else []
    played_gw_cols = [f"GW{i}" for i in range(1, max_played_gw + 1)]

    cum_table = _cumulative_points_table(raw_df, max_played_gw, all_managers)

    # 1. POINTS MATRIX
    if not raw_df.empty:
        points_pivot = raw_df.pivot(index="Teams", columns="GW", values="Points").reindex(columns=range(1, 39))
    else:
        points_pivot = pd.DataFrame(index=all_managers, columns=range(1, 39))

    points_pivot.columns = all_gw_cols
    points_pivot = points_pivot.astype("Int64")

    if played_gw_cols:
        totals = points_pivot[played_gw_cols].sum(axis=1, skipna=True).astype("Int64")
        play_counts = points_pivot[played_gw_cols].notna().sum(axis=1).replace(0, pd.NA)
        averages = (totals / play_counts).round(0).fillna(0).astype("Int64")
        points_pivot["Total"] = totals
        points_pivot["Average"] = averages
    else:
        points_pivot["Total"] = pd.array([0] * len(points_pivot), dtype="Int64")
        points_pivot["Average"] = pd.array([0] * len(points_pivot), dtype="Int64")

    points_pivot = points_pivot[["Total", "Average"] + all_gw_cols]

    # 2. WEEKLY PODIUM WINNERS
    winners_dict = {pos: {f"GW{gw}": "" for gw in range(1, 39)} for pos in range(1, 5)}
    played_df = raw_df[raw_df["GW"] <= max_played_gw] if max_played_gw else raw_df.iloc[0:0]

    if not played_df.empty:
        for gw in sorted(played_df["GW"].unique()):
            gw_df = played_df[played_df["GW"] == gw].copy()
            if gw in cum_table.columns:
                gw_df["CumTotal"] = gw_df["Teams"].map(cum_table[gw]).fillna(0)
            else:
                gw_df["CumTotal"] = 0

            gw_df = gw_df.sort_values(by=["Points", "CumTotal", "Teams"], ascending=[False, False, True])
            top4 = gw_df.head(4)
            for pos, team in enumerate(top4["Teams"].tolist(), start=1):
                winners_dict[pos][f"GW{int(gw)}"] = team

    winners_df = pd.DataFrame(winners_dict).T
    winners_df.index.name = "Winners"

    # 3. MOTM CASH
    motm_wins_count = {m: 0 for m in all_managers}
    motm_cash_won = {m: 0 for m in all_managers}
    all_month_names = list(GW_MONTH_MAPPING.keys())

    monthly_cash_matrix = pd.DataFrame(pd.NA, index=all_managers, columns=all_month_names, dtype="Int64")
    for month, gws in GW_MONTH_MAPPING.items():
        if all(gw <= max_played_gw for gw in gws):
            monthly_cash_matrix[month] = 0
            m_df = raw_df[raw_df["GW"].isin(gws)]
            if not m_df.empty:
                m_totals = m_df.groupby("Teams")["Points"].sum()
                winner, _, _ = _resolve_single_winner(m_totals, cum_table, max(gws))
                if winner is not None:
                    motm_wins_count[winner] += 1
                    motm_cash_won[winner] += MOTM_PRIZE
                    monthly_cash_matrix.loc[winner, month] = MOTM_PRIZE

    # 4. FINAL STANDINGS CASH
    season_cash_won = {m: 0 for m in all_managers}
    if max_played_gw == 38:
        final_ranks = points_pivot["Total"].sort_values(ascending=False).index.tolist()
        if len(final_ranks) >= 1:
            season_cash_won[final_ranks[0]] += SEASON_1ST_PRIZE
        if len(final_ranks) >= 2:
            season_cash_won[final_ranks[1]] += SEASON_2ND_PRIZE

    # 5. SUMMARY & CASH MATRIX
    summary_data = []
    cash_matrix = pd.DataFrame(pd.NA, index=all_managers, columns=all_gw_cols, dtype="Int64")

    for manager in all_managers:
        counts = {1: 0, 2: 0, 3: 0, 4: 0}
        for gw in range(1, max_played_gw + 1):
            col_name = f"GW{gw}"
            cash_matrix.loc[manager, col_name] = 0
            for pos in [1, 2, 3, 4]:
                if winners_dict[pos].get(col_name) == manager:
                    counts[pos] += 1
                    cash_matrix.loc[manager, col_name] = WEEKLY_PRIZE_MAP[pos]

        weekly_amount = sum(counts[p] * WEEKLY_PRIZE_MAP[p] for p in WEEKLY_PRIZE_MAP)
        motm_amount = motm_cash_won[manager]
        season_amount = season_cash_won[manager]
        total_cash = weekly_amount + motm_amount + season_amount

        summary_data.append({
            "Teams": manager,
            "1st": counts[1],
            "2nd": counts[2],
            "3rd": counts[3],
            "4th": counts[4],
            "MOTM Wins": motm_wins_count[manager],
            "Weekly Cash (₹)": int(weekly_amount),
            "MOTM Cash (₹)": int(motm_amount),
            "Season End Cash (₹)": int(season_amount),
            "Total Cash (₹)": int(total_cash)
        })

    if summary_data:
        summary_df = pd.DataFrame(summary_data).set_index("Teams")
        cash_matrix["Total Weekly Cash"] = cash_matrix[played_gw_cols].sum(axis=1) if played_gw_cols else 0
    else:
        summary_df = pd.DataFrame()

    completed_months = [m for m in all_month_names if monthly_cash_matrix[m].notna().any()]
    monthly_cash_matrix["Total MOTM Cash"] = (
        monthly_cash_matrix[completed_months].sum(axis=1, skipna=True).astype("Int64")
        if completed_months else pd.array([0] * len(all_managers), dtype="Int64")
    )

    return points_pivot, winners_df, summary_df, cash_matrix, monthly_cash_matrix, all_managers, played_gw_cols, cum_table

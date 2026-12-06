import os
import json
import pathlib
import datetime
from zoneinfo import ZoneInfo

import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fpl_core import fetch_league_df, build_dashboard_tables, prepare

LEAGUE_ID = os.environ.get("LEAGUE_ID", "23942")
TOKEN = os.environ["WEBEX_BOT_TOKEN"]
ROOM_ID = os.environ["WEBEX_ROOM_ID"]
STATE = pathlib.Path("state/last_posted_gw.json")
FORCE = os.environ.get("FORCE_POST") == "1"
IST = ZoneInfo("Asia/Kolkata")

# --- 1. Which GW is due, according to fixtures.json? ---
today = datetime.datetime.now(IST).date()
fixtures = json.loads(pathlib.Path("fixtures.json").read_text())["gameweeks"]
due = [
    int(f["gameweek"].replace("GW", ""))
    for f in fixtures
    if datetime.date.fromisoformat(f["league_tables_update"]) <= today
]
target_gw = max(due) if due else 0

last = json.loads(STATE.read_text())["gw"] if STATE.exists() else 0
if not FORCE and (target_gw == 0 or target_gw <= last):
    print(f"Nothing to post (today={today}, due GW={target_gw}, last posted={last})")
    raise SystemExit(0)

# --- 2. Build tables ---
raw_df, err = fetch_league_df(LEAGUE_ID)
if err:
    raise SystemExit(err)
raw_df, data_max = prepare(raw_df)

# Normal run: post the due GW. Forced test run: post whatever is latest.
max_gw = data_max if FORCE else target_gw
if max_gw > data_max or max_gw == 0:
    print(f"GW{max_gw} points not available yet (data goes to GW{data_max}); will retry next run")
    raise SystemExit(0)

raw_df = raw_df[raw_df["GW"] <= max_gw]
points_pivot, winners_df, summary_df, *_ = build_dashboard_tables(raw_df, max_gw)

gw_col = f"GW{max_gw}"
gw_tbl = (
    points_pivot[[gw_col, "Total"]].astype(int)
    .sort_values([gw_col, "Total"], ascending=False)
    .reset_index()
    .rename(columns={"Teams": "Manager", gw_col: f"GW{max_gw} Pts"})
)

cash_tbl = (
    summary_df.sort_values("Total Cash (₹)", ascending=False)
    [["1st", "2nd", "3rd", "4th", "MOTM Wins", "Total Cash (₹)"]]
    .reset_index()
    .rename(columns={"Teams": "Manager"})
)

# --- 3. Render to image ---
def draw(ax, df, title, medal_rows=0):
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left")
    t = ax.table(cellText=df.values, colLabels=df.columns, loc="upper center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.5)
    for (r, c), cell in t.get_celld().items():
        if r == 0:
            cell.set_facecolor("#37003c")
            cell.set_text_props(color="white", weight="bold")
    medals = ["#FFD700", "#C0C0C0", "#CD7F32", "#4472C4"]
    for i in range(min(medal_rows, len(df))):
        for c in range(len(df.columns)):
            t[i + 1, c].set_facecolor(medals[i])

fig, axes = plt.subplots(
    2, 1, figsize=(9, 1.2 + 0.45 * (len(gw_tbl) + len(cash_tbl)) + 1.5)
)
draw(axes[0], gw_tbl, f"GW{max_gw} Results", medal_rows=4)
draw(axes[1], cash_tbl, "Podium Counts & Total Cash Won")
fig.tight_layout()
fig.savefig("snapshot.png", dpi=150, bbox_inches="tight")

# --- 4. Post to Webex ---
top = gw_tbl.iloc[0]
with open("snapshot.png", "rb") as f:
    r = requests.post(
        "https://webexapis.com/v1/messages",
        headers={"Authorization": f"Bearer {TOKEN}"},
        data={
            "roomId": ROOM_ID,
            "markdown": f"⚽ **GW{max_gw} is done!** Top scorer: **{top['Manager']}** ({top.iloc[1]} pts)",
        },
        files={"files": ("snapshot.png", f, "image/png")},
        timeout=60,
    )
r.raise_for_status()

# Forced test posts must not use up the real post
if not FORCE:
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps({"gw": max_gw}))
print(f"Posted GW{max_gw}")

import pandas as pd
from nba_api.stats.endpoints import playergamelog
from nba_api.stats.static import players
from services.shared_cache import PLAYER_GAME_LOG_CACHE
from rapidfuzz import process
from datetime import datetime
import re, os, time, random, json, unicodedata, sqlite3


NAME_MAP_FILE = "data/name_map.json"

def save_name_map(name_map, path=NAME_MAP_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(name_map, f, indent=2)

def load_name_map(path=NAME_MAP_FILE):
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)

cached_name_map = load_name_map()

if cached_name_map:
    print("[INFO] Loaded NAME_MAP from JSON cache.")
    NAME_MAP = cached_name_map
else:
    print("[INFO] Fetching player list from nba_api and saving to JSON...")
    ALL_PLAYERS = players.get_players()
    NAME_MAP = {p['full_name']: p['id'] for p in ALL_PLAYERS}
    save_name_map(NAME_MAP)

NAME_LIST = list(NAME_MAP.keys())
CURRENT_SEASON = datetime.now().year - 1
DB_FILE = "data/nba_cache.db"
FAILED_CACHE = []

NAME_ALIASES = {
    "Nicolas Claxton": "Nic Claxton"
}

DEFAULT_SCORING = {
    "points": {
        "PTS": 1,
        "REB": 1.2,
        "AST": 1.5,
        "STL": 3,
        "BLK": 3,
        "TOV": -1
    },
    "8cat": ["PTS", "REB", "AST", "STL", "BLK", "FG_PCT", "FT_PCT", "FG3M"],
    "9cat": ["PTS", "REB", "AST", "STL", "BLK", "FG_PCT", "FT_PCT", "FG3M", "TOV"]
}

def warm_game_log_cache(roster, season=CURRENT_SEASON, n=100):
    print("[INFO] Preloading game logs...")
    for player_name in roster:
        try:
            pid = NAME_MAP[player_name]  # ⚠️ Now using player ID
            gl = playergamelog.PlayerGameLog(player_id=pid, season=season)
            df = gl.get_data_frames()[0].head(n)

            required_cols = ["PTS", "REB", "AST", "STL", "BLK", "TOV"]
            if df.empty or not set(required_cols).issubset(df.columns) or (df[required_cols].sum().sum() == 0):
                print(f"[WARN] Skipping {player_name}: missing or zeroed stats.")
                continue


            PLAYER_GAME_LOG_CACHE[str(pid)] = df  # ⚠️ Store using player ID
            time.sleep(random.uniform(0.7, 1.5))
        except Exception as e:
            print(f"[WARN] Could not cache {player_name}: {e}")

def save_cache_to_sqlite(cache, db_file=DB_FILE):
    os.makedirs(os.path.dirname(db_file), exist_ok=True)
    conn = sqlite3.connect(db_file)
    table_map = {}

    for player_id, df in cache.items():
        table_name = str(player_id)  # ⚠️ Table name = player ID string
        df.to_sql(table_name, conn, if_exists='replace', index=False)
        table_map[str(player_id)] = table_name

        try:
            test_df = pd.read_sql_query(f'SELECT * FROM "{table_name}" LIMIT 1', conn)
            print(f"[OK] Saved player ID {player_id}: {test_df.to_dict(orient='records')[0]}")
        except Exception as e:
            print(f"[WARN] Failed to verify save for ID {player_id}: {e}")

    with open("data/table_map.json", "w") as f:
        json.dump(table_map, f)

    conn.close()

def load_cache_from_sqlite(roster, db_file=DB_FILE):
    cache = {}
    conn = sqlite3.connect(db_file)

    with open("data/table_map.json") as f:
        table_map = json.load(f)


    for player_name in roster:
        try:
            pid = str(NAME_MAP[player_name])
            table_name = table_map.get(pid)

            if not table_name:
                print(f"[WARN] No table mapping found for {player_name} (ID {pid}), skipping.")
                continue

            df = pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)

            if df.empty:
                print(f"[WARN] Table for {player_name} exists but returned empty DataFrame.")
                continue

            cache[pid] = df
        

        except Exception as e:
            print(f"[ERROR] Failed to load {player_name} (ID {pid}): {e}")

    conn.close()

    print(f"[INFO] Final PLAYER_GAME_LOG_CACHE snapshot: {len(cache)} players loaded")
    print(f"[INFO] Cache keys (player IDs): {list(cache.keys())[:10]} ...")

    return cache




def ensure_cache(roster, season=CURRENT_SEASON, n=100):
    if os.path.exists(DB_FILE):
        print("[INFO] Loading cached data from SQLite...")

        PLAYER_GAME_LOG_CACHE.clear()
        PLAYER_GAME_LOG_CACHE.update(load_cache_from_sqlite(roster))
        # Normalize all GAME_DATEs to datetime
        for pid, df in PLAYER_GAME_LOG_CACHE.items():
            if not pd.api.types.is_datetime64_any_dtype(df["GAME_DATE"]):
                df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")


    else:
        print("[INFO] Warming up cache and saving to SQLite...")
        warm_game_log_cache(roster, season=season, n=n)
        save_cache_to_sqlite(PLAYER_GAME_LOG_CACHE, DB_FILE)

    missing = [p for p in roster if str(NAME_MAP[p]) not in PLAYER_GAME_LOG_CACHE]
    for name in missing:
        print(f"  - {name!r}")

    filtered_roster = [p for p in roster if str(NAME_MAP[p]) in PLAYER_GAME_LOG_CACHE]
    print(f"[INFO] Using {len(filtered_roster)} players out of {len(roster)} (filtered out {len(roster) - len(filtered_roster)})")


    return filtered_roster

def sanitize_table_name(name):
    name = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode('ascii')
    return name.replace(" ", "_").replace("'", "").replace(".", "").replace("-", "_")

def get_last_n_games(player_id, n=5, before_date=None):
    """
    Returns the last n games for the player (by player_id) before a given date.
    If before_date is None, returns last n games overall.

    Args:
        player_id (str or int): NBA player ID
        n (int): Number of games to retrieve
        before_date (str or None): Optional cutoff date in 'YYYY-MM-DD' format

    Returns:
        pd.DataFrame: DataFrame of last n games (may be less if not enough games)
    """
    pid = str(player_id)
    if pid not in PLAYER_GAME_LOG_CACHE:
        return pd.DataFrame()

    df = PLAYER_GAME_LOG_CACHE[pid].copy()
    if before_date is not None:
        try:
            cutoff = datetime.strptime(before_date, "%Y-%m-%d")
            df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
            df = df[df["GAME_DATE"] < cutoff]
        except Exception as e:
            #print(f"[WARN] Invalid before_date: {before_date} for player {player_id}: {e}")
            return pd.DataFrame()

    df_sorted = df.sort_values("GAME_DATE", ascending=False)
    return df_sorted.head(n)


def compute_rolling_features(player_id, target_date, n):
    """
    Computes rolling average stats over the last n games before a given target date.

    Args:
        player_id (str or int): NBA player ID
        target_date (str): Date in 'YYYY-MM-DD' format
        n (int): Number of previous games to average over

    Returns:
        dict: Rolling average stats (e.g., 'rolling_pts_avg', 'rolling_ast_avg', etc.)
    """
    print(f"[DEBUG] Computing rolling features for player {player_id} before {target_date} using last {n} games")

    games_df = get_last_n_games(player_id, n=n, before_date=target_date)

    if games_df.empty or len(games_df) < 1:
        return {
            "rolling_pts_avg": 0,
            "rolling_reb_avg": 0,
            "rolling_ast_avg": 0,
            "rolling_stl_avg": 0,
            "rolling_blk_avg": 0,
            "rolling_tov_avg": 0
        }

    return {
        "rolling_pts_avg": games_df["PTS"].mean(),
        "rolling_reb_avg": games_df["REB"].mean(),
        "rolling_ast_avg": games_df["AST"].mean(),
        "rolling_stl_avg": games_df["STL"].mean(),
        "rolling_blk_avg": games_df["BLK"].mean(),
        "rolling_tov_avg": games_df["TOV"].mean()
    }


def normalize_name(name: str) -> str:
    name = unicodedata.normalize('NFKD', name)
    name = name.encode('ascii', 'ignore').decode('utf-8')
    name = name.replace("'", "").replace(".", "")
    name = re.sub(r"\s+", " ", name).strip()
    return name

def resolve_player_name(name, threshold=85):
    if name in NAME_ALIASES:
        name = NAME_ALIASES[name]
    name = normalize_name(name).strip()
    match, score, _ = process.extractOne(name, [normalize_name(n) for n in NAME_LIST])
    if score >= threshold:
        for original_name in NAME_LIST:
            if normalize_name(original_name) == normalize_name(match):
                return original_name
    return None

def filter_dataframe_by_league(df, league_type):
    if league_type == "points":
        return df[["PTS", "REB", "AST", "STL", "BLK", "TOV"]]
    elif league_type == "8cat":
        return df[["PTS", "REB", "AST", "STL", "BLK", "FG_PCT", "FT_PCT", "FG3M"]]
    elif league_type == "9cat":
        return df[["PTS", "REB", "AST", "STL", "BLK", "FG_PCT", "FT_PCT", "FG3M", "TOV"]]
    else:
        raise ValueError(f"Unsupported league type: {league_type}")

def calculate_fantasy_score(df, scoring_rules):
    return df.apply(
        lambda row: sum(float(row[stat]) * scoring_rules.get(stat, 0) for stat in scoring_rules),
        axis=1
    ).astype(float)

def build_player_boxscore(player_name, season=CURRENT_SEASON, n=30, league_type="points"):
    df = get_last_n_games(player_name, n=n)
    if df.empty or "MATCHUP" not in df.columns:
        return pd.DataFrame(), None

    filtered_df = filter_dataframe_by_league(df, league_type)
    if league_type == "points":
        fantasy_scores = calculate_fantasy_score(filtered_df, DEFAULT_SCORING["points"])
        filtered_df = filtered_df.copy()
        filtered_df["fantasy_score"] = fantasy_scores

    last_matchup = df.iloc[0]["MATCHUP"]
    return filtered_df, last_matchup

def build_roster_boxscores(player_names, season=CURRENT_SEASON, n=30, league_type="points"):
    roster_data = {}
    for name in player_names:
        try:
            df, _ = build_player_boxscore(name, season=season, n=n, league_type=league_type)
            roster_data[name] = df
        except ValueError as e:
            print(f"Warning: {e}")
    return roster_data

def get_player_matchup_logs(player_name, opponent, n=5):
    pid = NAME_MAP[player_name]  # ⚠️ Use player ID
    if pid not in PLAYER_GAME_LOG_CACHE:
        print(f"[WARN] {player_name} not in cache. Attempting fallback API call...")
        try:
            gl = playergamelog.PlayerGameLog(player_id=pid, season=CURRENT_SEASON)
            df = gl.get_data_frames()[0]
            PLAYER_GAME_LOG_CACHE[pid] = df
        except Exception as e:
            raise ValueError(f"[ERROR] {player_name} could not be fetched from API: {e}")

    df = PLAYER_GAME_LOG_CACHE[pid]
    opponent_pattern = re.escape(opponent)
    return df[df["MATCHUP"].str.contains(opponent_pattern, case=False, na=False)].head(n)

def get_player_metadata():
    return [{
        "id": p["id"],
        "name": p["full_name"],
        "headshot": f"https://cdn.nba.com/headshots/nba/latest/1040x760/{p['id']}.png"
    } for p in players.get_players()]

def validate_dataset(df):
    if df.empty:
        raise RuntimeError("[FATAL] Dataset is empty. Likely due to API or cache failures.")
    if "fantasy_score" not in df.columns:
        raise RuntimeError("[FATAL] 'fantasy_score' column missing.")
    if df["fantasy_score"].sum() == 0:
        raise RuntimeError("[FATAL] All fantasy scores are zero. Check scoring or API source.")

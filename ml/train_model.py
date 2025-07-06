import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV
from math import sqrt

from services.nba_data import * 
from services.rankings_scraper import * 
from services.shared_cache import PLAYER_GAME_LOG_CACHE
print("[DEBUG] train_model.py cache id:", id(PLAYER_GAME_LOG_CACHE))



FEATURES = ["PTS", "REB", "AST", "STL", "BLK", "TOV", "FG_PCT", "FT_PCT", "FG3M"]


def prepare_dataset(roster, season="2023", n=30, league_type="points"):
    frames = []
    for player_name in roster:
        pid = str(NAME_MAP[player_name]) 
        if pid not in PLAYER_GAME_LOG_CACHE:
            print(f"[WARN] [ERROR] No game log found in cache for {player_name}")
            continue

        df = PLAYER_GAME_LOG_CACHE[pid]
        if df.empty or "MATCHUP" not in df.columns:
            print(f"[WARN] Invalid or empty log for {player_name}, skipping.")
            continue

        try:
            working_df = df.copy()

            # Compute fantasy score based on filtered league scoring fields
            filtered_df = filter_dataframe_by_league(working_df, league_type)
            if league_type == "points":
                fantasy_scores = calculate_fantasy_score(filtered_df, DEFAULT_SCORING["points"])
                working_df["fantasy_score"] = fantasy_scores

            working_df["player"] = player_name
            frames.append(working_df)

        except Exception as e:
            print(f"[WARN] Error processing {player_name}: {e}")

    final_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return final_df



def train_random_forest(df):
    X = df[FEATURES]
    y = df["fantasy_score"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [None, 10, 20],
        'max_features': ['sqrt', 'log2']
    }
    grid = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=3)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    preds = best_model.predict(X_test)
    rmse = sqrt(mean_squared_error(y_test, preds))
    print("Random Forest RMSE:", rmse)

    return best_model, preds, y_test


def train_xgboost(df):
    X = df[FEATURES]
    y = df["fantasy_score"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 6],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    grid = GridSearchCV(xgb.XGBRegressor(random_state=42), param_grid, cv=3)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    preds = best_model.predict(X_test)
    rmse = sqrt(mean_squared_error(y_test, preds))
    print("XGBoost RMSE:", rmse)

    return best_model, preds, y_test


def blended_model(random_forest_preds, xgboost_preds):
    return 0.5 * np.array(random_forest_preds) + 0.5 * np.array(xgboost_preds)


if __name__ == "__main__":
    scraped_names = scrape_top200_player_names()
    roster = []
    for name in scraped_names:
        resolved = resolve_player_name(name)
        if resolved:
            roster.append(resolved)
        else:
            print(f"[WARN] Could not resolve name: {name}")
    print(f"[INFO] Final resolved roster size: {len(roster)}")

    for name in roster:
        if name not in NAME_MAP:
            print(f"[WARN] {name} not found in NAME_MAP!")
    
    filtered_roster = ensure_cache(roster)
    print("[DEBUG] PLAYER_GAME_LOG_CACHE size before dataset prep:", len(PLAYER_GAME_LOG_CACHE))

    print("[DEBUG] Verifying PLAYER_GAME_LOG_CACHE state before dataset prep:")
    print(f"  Cache size: {len(PLAYER_GAME_LOG_CACHE)}")
    for p in filtered_roster[:5]:
        pid = str(NAME_MAP[p])
        if pid in PLAYER_GAME_LOG_CACHE:
            print(f"  {p} (ID {pid}): {len(PLAYER_GAME_LOG_CACHE[pid])} rows")
        else:
            print(f"  {p} (ID {pid}) not found in PLAYER_GAME_LOG_CACHE")

    df = prepare_dataset(filtered_roster)
    validate_dataset(df)
    print("[DEBUG] Available columns:", df.columns.tolist())

    rf_model, rf_preds, rf_y = train_random_forest(df)
    xgb_model, xgb_preds, xgb_y = train_xgboost(df)

    blended_preds = 0.5 * np.array(rf_preds) + 0.5 * np.array(xgb_preds)
    blended_rmse = sqrt(mean_squared_error(rf_y, blended_preds))
    print("Blended RMSE:", blended_rmse)
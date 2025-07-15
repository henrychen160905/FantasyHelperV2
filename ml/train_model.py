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
from ml.model_utilities import save_model, load_model, model_exists, extract_model_features

CURRENT_SEASON = datetime.now().year - 1

FEATURES = ["PTS", "REB", "AST", "STL", "BLK", "TOV", "FG_PCT", "FT_PCT", "FG3M"]

def prepare_dataset(roster, season=CURRENT_SEASON, n=30, league_type="points", rolling_n=7):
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
            # Compute fantasy score
            filtered_df = filter_dataframe_by_league(working_df, league_type)
            if league_type == "points":
                fantasy_scores = calculate_fantasy_score(filtered_df, DEFAULT_SCORING["points"])
                working_df["fantasy_score"] = fantasy_scores

            if len(working_df) < rolling_n:
                print(f"[INFO] Skipping {player_name}: only {len(working_df)} games available.")
                continue

            # Drop first N games because they dont have rolling windows
            working_df = working_df.sort_values("GAME_DATE").iloc[rolling_n:].copy()

            # 🆕 Add rolling averages per row
            rolling_features = []
            for idx, row in working_df.iterrows():
                game_date = row["GAME_DATE"]
                print(f"[DEBUG] Row GAME_DATE: {row['GAME_DATE']} → type: {type(row['GAME_DATE'])}")
                game_date = pd.to_datetime(row["GAME_DATE"]).strftime("%Y-%m-%d")
                rolling = compute_rolling_features(pid, game_date, n=rolling_n)
                print(rolling)  # Will show 0s if features are missing
                rolling_features.append(rolling)

            # Merge the rolling features into the df
            rolling_df = pd.DataFrame(rolling_features)
            working_df = pd.concat([working_df.reset_index(drop=True), rolling_df], axis=1)

            # Add player name
            working_df["player"] = player_name

            frames.append(working_df)

        except Exception as e:
            print(f"[WARN] Error processing {player_name}: {e}")

    final_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    print(f"[DEBUG] Final training dataset rows: {len(final_df)}")
    return final_df



def train_random_forest(df):
    X = extract_model_features(df)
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

    return best_model, preds, y_test, X_test


def train_xgboost(df):
    X = extract_model_features(df)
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

    return best_model, preds, y_test, X_test



def blended_model(random_forest_preds, xgboost_preds):
    return 0.5 * np.array(random_forest_preds) + 0.5 * np.array(xgboost_preds)


if __name__ == "__main__":
    print(CURRENT_SEASON)
    scraped_names = scrape_top200_player_names() #change later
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

    for p in filtered_roster[:5]:
        pid = str(NAME_MAP[p])
        if pid in PLAYER_GAME_LOG_CACHE:
            print(f"  {p} (ID {pid}): {len(PLAYER_GAME_LOG_CACHE[pid])} rows")
        else:
            print(f"  {p} (ID {pid}) not found in PLAYER_GAME_LOG_CACHE")

    df = prepare_dataset(filtered_roster, rolling_n=7)
    validate_dataset(df)
    print("[DEBUG] Available columns:", df.columns.tolist())

    if model_exists("rf_model") and model_exists("xgb_model"):
        rf_model, X_rf_test, y_rf_test = load_model("rf_model")
        xgb_model, X_xgb_test, y_xgb_test = load_model("xgb_model")
        print("[INFO] Loaded models from disk")

        rf_preds = rf_model.predict(X_rf_test)
        xgb_preds = xgb_model.predict(X_xgb_test)
        rf_y = y_rf_test

    else:
        rf_model, rf_preds, rf_y, X_rf_test = train_random_forest(df)
        xgb_model, xgb_preds, _, X_xgb_test = train_xgboost(df)

        save_model(rf_model, X_rf_test, rf_y, "rf_model")
        save_model(xgb_model, X_xgb_test, rf_y, "xgb_model")

    rf_rmse = sqrt(mean_squared_error(rf_y, rf_preds))
    xgb_rmse = sqrt(mean_squared_error(rf_y, xgb_preds))
    blended_preds = 0.5 * np.array(rf_preds) + 0.5 * np.array(xgb_preds)
    blended_rmse = sqrt(mean_squared_error(rf_y, blended_preds))

    print(f"Random Forest RMSE: {rf_rmse}")
    print(f"XGBoost RMSE: {xgb_rmse}")
    print(f"Blended RMSE: {blended_rmse}")

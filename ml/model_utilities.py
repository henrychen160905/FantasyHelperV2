import os
import joblib

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def save_model(model, X_test, y_test, name: str):
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    joblib.dump((model, X_test, y_test), path)
    print(f"[INFO] Model saved to {path}")


def load_model(name: str):
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"[ERROR] Model file not found: {path}")
    print(f"[INFO] Loading model from {path}")
    return joblib.load(path)

def model_exists(name: str) -> bool:
    return os.path.exists(os.path.join(MODEL_DIR, f"{name}.joblib"))

def extract_model_features(df):
    return df[[
        "PTS", "REB", "AST", "STL", "BLK", "TOV", "FG_PCT", "FT_PCT", "FG3M",
        "rolling_pts_avg", "rolling_reb_avg", "rolling_ast_avg",
        "rolling_stl_avg", "rolling_blk_avg", "rolling_tov_avg"
    ]]
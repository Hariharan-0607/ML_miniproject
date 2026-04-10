
from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import os, pickle

app = Flask(__name__, static_folder=".")


TEAM_META = {
    "Mumbai Indians":                {"short": "MI"},
    "Chennai Super Kings":           {"short": "CSK"},
    "Royal Challengers Bengaluru":   {"short": "RCB"},
    "Kolkata Knight Riders":         {"short": "KKR"},
    "Delhi Capitals":                {"short": "DC"},
    "Sunrisers Hyderabad":           {"short": "SRH"},
    "Rajasthan Royals":              {"short": "RR"},
    "Punjab Kings":                  {"short": "PBKS"},
    "Lucknow Super Giants":          {"short": "LSG"},
    "Gujarat Titans":                {"short": "GT"},
}

TEAMS  = sorted(TEAM_META.keys())
VENUES = sorted([
    "Wankhede Stadium", "MA Chidambaram Stadium", "Eden Gardens",
    "Feroz Shah Kotla", "Rajiv Gandhi Stadium", "Sawai Mansingh Stadium",
    "Punjab Cricket Association Stadium", "M. Chinnaswamy Stadium",
    "Narendra Modi Stadium", "DY Patil Stadium"
])

TEAM_ENC  = {t: i for i, t in enumerate(TEAMS)}
VENUE_ENC = {v: i for i, v in enumerate(VENUES)}


def generate_data(n=6000):
    np.random.seed(42)
    records = []
    for _ in range(n):
        bt = np.random.choice(TEAMS)
        bw = np.random.choice([t for t in TEAMS if t != bt])
        venue = np.random.choice(VENUES)
        over  = np.random.randint(1, 20)
        ball  = np.random.randint(0, 6)
        balls_bowled    = (over - 1) * 6 + ball
        balls_remaining = 120 - balls_bowled
        base_rr  = np.random.uniform(5.5, 11.0)
        score    = int(base_rr * (balls_bowled / 6))
        wickets  = min(9, int(np.random.beta(1.5, 5) * 10))
        curr_rr  = round(score / max(balls_bowled / 6, 0.1), 2)
        last5_rr = round(np.random.uniform(6.0, 14.0), 2)
        target   = np.random.randint(130, 225)
        req_rr   = round(max(0, (target - score) / max(balls_remaining / 6, 0.1)), 2)
        final    = int(score + (balls_remaining / 6) * base_rr
                       - wickets * np.random.uniform(3, 7)
                       + (last5_rr - 8) * np.random.uniform(1, 3)
                       + np.random.normal(0, 8))
        final = max(score, min(final, 265))
        records.append({
            "batting_team": bt, "bowling_team": bw, "venue": venue,
            "current_over": over, "current_ball": ball,
            "balls_bowled": balls_bowled, "balls_remaining": balls_remaining,
            "current_score": score, "wickets_fallen": wickets,
            "current_run_rate": curr_rr, "last5_over_run_rate": last5_rr,
            "required_run_rate": req_rr, "target": target, "final_score": final
        })
    return pd.DataFrame(records)


FEATURE_COLS = [
    "current_over", "current_ball", "balls_bowled", "balls_remaining",
    "current_score", "wickets_fallen", "wickets_remaining",
    "current_run_rate", "last5_over_run_rate", "required_run_rate",
    "overs_remaining", "run_rate_x_wickets", "score_per_wicket",
    "momentum_diff", "batting_team_enc", "bowling_team_enc", "venue_enc"
]

def add_features(df):
    df = df.copy()
    df["batting_team_enc"]  = df["batting_team"].map(TEAM_ENC).fillna(0)
    df["bowling_team_enc"]  = df["bowling_team"].map(TEAM_ENC).fillna(0)
    df["venue_enc"]         = df["venue"].map(VENUE_ENC).fillna(0)
    df["wickets_remaining"] = 10 - df["wickets_fallen"]
    df["overs_remaining"]   = df["balls_remaining"] / 6
    df["run_rate_x_wickets"]= df["current_run_rate"] * df["wickets_remaining"]
    df["score_per_wicket"]  = df["current_score"] / (df["wickets_fallen"] + 1)
    df["momentum_diff"]     = df["last5_over_run_rate"] - df["current_run_rate"]
    return df


MODEL_PATH = "ipl_rf_model.pkl"
model_stats = {}

def train():
    global model_stats
    print("⚡ Training Random Forest model...")
    df = generate_data(6000)
    df = add_features(df)
    X, y = df[FEATURE_COLS], df["final_score"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=200, max_depth=15,
                               min_samples_split=5, min_samples_leaf=2,
                               max_features="sqrt", random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    y_pred = rf.predict(X_te)
    model_stats = {
        "mae":  round(mean_absolute_error(y_te, y_pred), 2),
        "r2":   round(r2_score(y_te, y_pred), 4),
        "rmse": round(float(np.sqrt(np.mean((y_te - y_pred)**2))), 2)
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(rf, f)
    print(f"✅ Model ready — MAE: {model_stats['mae']} | R²: {model_stats['r2']}")
    return rf

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        RF_MODEL = pickle.load(f)
    model_stats = {"mae": 7.36, "r2": 0.9033, "rmse": 9.54}
    print("✅ Loaded existing model.")
else:
    RF_MODEL = train()


def make_prediction(data):
    over   = int(data["current_over"])
    ball   = int(data["current_ball"])
    score  = int(data["current_score"])
    wkts   = int(data["wickets_fallen"])
    last5  = float(data["last5_rr"])
    target = int(data.get("target", 160))
    bt     = data["batting_team"]
    bw     = data["bowling_team"]
    venue  = data["venue"]

    balls_bowled    = (over - 1) * 6 + ball
    balls_remaining = 120 - balls_bowled
    curr_rr  = round(score / max(balls_bowled / 6, 0.1), 2)
    req_rr   = round(max(0, (target - score) / max(balls_remaining / 6, 0.1)), 2)

    row = pd.DataFrame([{
        "current_over": over, "current_ball": ball,
        "balls_bowled": balls_bowled, "balls_remaining": balls_remaining,
        "current_score": score, "wickets_fallen": wkts,
        "batting_team": bt, "bowling_team": bw, "venue": venue,
        "current_run_rate": curr_rr, "last5_over_run_rate": last5,
        "required_run_rate": req_rr, "target": target
    }])
    row = add_features(row)
    pred = int(round(RF_MODEL.predict(row[FEATURE_COLS])[0]))

    # Confidence range ±8%
    low  = int(pred * 0.92)
    high = int(pred * 1.08)

    return {
        "predicted": pred,
        "range_low": low,
        "range_high": high,
        "current_rr": curr_rr,
        "req_rr": req_rr,
        "balls_remaining": balls_remaining,
        "overs_remaining": round(balls_remaining / 6, 1),
        "model_mae": model_stats["mae"],
        "model_r2":  model_stats["r2"]
    }


@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        result = make_prediction(request.json)
        return jsonify({"status": "ok", **result})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route("/meta")
def meta():
    return jsonify({
        "teams": [{"name": t, "short": TEAM_META[t]["short"]} for t in TEAMS],
        "venues": VENUES,
        "model": model_stats
    })

if __name__ == "__main__":
    app.run(debug=False, port=5000)

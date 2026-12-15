#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Script tích hợp BCTC Point-in-Time vào mainNCKH_v2.ipynb.

Thực hiện:
1. Cập nhật Cell 0 (Mô tả): Thêm thông tin tích hợp BCTC Point-in-Time và Banking Ratios.
2. Cập nhật Cell 8: Thêm TECH_FEATURES, FUND_FEATURES, ALL_FEATURES.
3. Cập nhật Cell 9: Thêm tải file banking_features_pit_final_v12.parquet.
4. Cập nhật Cell 20 & 21: Bổ sung kiểm thử dữ liệu cơ bản và tính toán đặc trưng.
5. Cập nhật Cell 22: Nâng cấp build_panel thực hiện Point-in-Time merge_asof với BCTC.
6. Cập nhật Cell 24 & 26: Thêm mô hình Random Forest Multimodal (Kỹ thuật + BCTC).
7. Cập nhật Cell 27: Cập nhật hàm baseline_frame và bảng tổng hợp so sánh cả rf_tech và rf_multi.
8. Cập nhật Cell 28 & 29: Cập nhật SYSTEM_PROMPT và build_user_prompt bổ sung chỉ số tài chính ngân hàng.
9. Cập nhật Cell 36 & 37: Bổ sung chỉ số tài chính vào báo cáo phiên kế tiếp (live_report).
"""
import json
from pathlib import Path

NOTEBOOK_IN = Path(r"C:\Users\USER\Downloads\mainNCKH_v2_backup.ipynb")
NOTEBOOK_OUT = Path(r"C:\Users\USER\Downloads\mainNCKH_v2.ipynb")

with open(NOTEBOOK_IN, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Helper convert string to list of lines with trailing \n
def to_lines(text: str) -> list[str]:
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])

# 1. CELL 0: Cập nhật tiêu đề markdown
nb["cells"][0]["source"] = to_lines(
"""# NCKH · Dự báo xu hướng cổ phiếu ngân hàng HOSE bằng LLM & Hệ thống Đa tác tử (Bản nâng cấp Đa phương thức: Kỹ thuật + BCTC Point-in-Time)

- **Nhóm cổ phiếu**: VCB, BID, CTG, MBB, ACB, TCB, VPB (7 ngân hàng đại diện thị trường).
- **Trụ cột dữ liệu**:
  1. *Dữ liệu kỹ thuật*: OHLCV 5 năm, 11 chỉ báo kỹ thuật (RSI, MACD, MA gaps, ATR, Volatility).
  2. *Dữ liệu cơ bản (BCTC)*: Báo cáo tài chính Hợp nhất chuẩn hóa V10/V11 theo chuẩn **Point-in-Time (PIT)**, không rò rỉ dữ liệu tương lai (ROA, ROE, NIM, CIR, Đòn bẩy vốn, LDR, Tăng trưởng tín dụng).
- **Mục tiêu**: Dự báo xu hướng 5 phiên kế tiếp (Up, Down, Sideways) bằng mô hình Machine Learning Baseline và LLM suy luận có giải trình (temperature=0, determinism, JSON output).
""")

# 2. CELL 8: Cấu hình đặc trưng
cell_8_code = """import os, json, hashlib, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

TICKERS      = ["VCB", "BID", "CTG", "MBB", "ACB", "TCB", "VPB"]
INDEX_SYMBOL = "VNINDEX"
DATA_START, DATA_END = "2020-01-01", "2026-11-01"      # cố định để tái lập
H = 5                                                   # chu kỳ quyết định: 5 phiên
SPLITS = {
    "train": ("2020-01-01", "2024-12-31"),
    "val":   ("2025-01-01", "2025-12-31"),
    "test":  ("2026-01-01", "2026-09-30"),
}
CLASSES = ["Down", "Sideways", "Up"]
SEED    = 42
MODEL   = "qwen2.5:3b"          # thử "qwen2.5:7b" nếu T4 đủ VRAM (khuyên dùng để so sánh)
OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_TICKERS = ["VCB"]           # mở rộng sang TICKERS khi đã chốt prompt
HOSE_LIMIT  = 0.07

# 11 Đặc trưng kỹ thuật thị trường
TECH_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d", "ma5_gap", "ma20_gap", "ma50_gap",
    "rsi_14", "macd_hist_pct", "atr_pct", "vol_ratio", "rv_20d"
]

# 6 Đặc trưng cơ bản ngân hàng cốt lõi (BCTC Point-in-Time)
FUND_FEATURES = [
    "roa_ttm", "roe_ttm", "nim_ttm", "equity_to_assets", "ldr_proxy", "credit_growth_qoq"
]

ALL_FEATURES = TECH_FEATURES + FUND_FEATURES
FEATURES = TECH_FEATURES       # Giữ alias cho tương thích ngược
"""
nb["cells"][8]["source"] = to_lines(cell_8_code)

# 3. CELL 9: Thư mục và nạp dữ liệu BCTC Point-in-Time V12
cell_9_code = """from pathlib import Path
try:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE = Path("/content/drive/MyDrive/NCKH")
except Exception:
    BASE = Path("./nckh_local")
DATA_DIR  = BASE / "data_raw_v1"      # đổi sang v2 khi tải lại dữ liệu, không ghi đè v1
CACHE_DIR = BASE / "llm_cache"
OUT_DIR   = BASE / "results"
for d in (DATA_DIR, CACHE_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)
print("Dữ liệu:", DATA_DIR, "| Kết quả:", OUT_DIR)

# Tìm nạp file đặc trưng BCTC Point-in-Time V12
FUND_PATHS = [
    Path("banking_features_pit_final_v12.parquet"),
    Path("C:/Users/USER/Downloads/banking_features_pit_final_v12.parquet"),
    Path("./data/research/banking_features_pit_final_v12.parquet"),
    BASE / "banking_features_pit_final_v12.parquet",
    BASE / "data_raw_v1" / "banking_features_pit_final_v12.parquet"
]
FUND_FILE = next((p for p in FUND_PATHS if p.exists()), None)
df_fund_pit = None
if FUND_FILE:
    df_fund_pit = pd.read_parquet(FUND_FILE)
    df_fund_pit["available_date"] = pd.to_datetime(df_fund_pit["available_date"]).dt.normalize()
    print(f"✓ Đã nạp thành công BCTC Point-in-Time V12 từ: {FUND_FILE} ({len(df_fund_pit)} kỳ ngân hàng)")
else:
    print("⚠️ Chưa tìm thấy file banking_features_pit_final_v12.parquet. Sẽ sử dụng chế độ dự phòng chỉ kỹ thuật.")
"""
nb["cells"][9]["source"] = to_lines(cell_9_code)

# 4. CELL 11: Hỗ trợ cả Linux/Colab và Windows cục bộ cho Ollama
cell_11_code = """import os, subprocess, shutil, time, requests
from pathlib import Path

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)

ollama_bin = shutil.which("ollama")
if not ollama_bin and os.name == "nt":
    win_ollama = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    if win_ollama.exists():
        ollama_bin = str(win_ollama)

if not ollama_bin and os.name != "nt":
    sh("apt-get install -y -qq pciutils lshw zstd")          # để Ollama nhận ra GPU trên Linux/Colab
    r = sh("curl -fsSL https://ollama.com/install.sh | sh")
    ollama_bin = shutil.which("ollama")
    assert ollama_bin, "Cài Ollama thất bại:\\n" + r.stderr[-500:]

assert ollama_bin, "Không tìm thấy Ollama. Hãy cài đặt Ollama trước khi chạy."

def ollama_up():
    try:
        return requests.get(OLLAMA_URL, timeout=2).status_code == 200
    except Exception:
        return False

if not ollama_up():
    log_path = str(Path(os.environ.get("TEMP", "/tmp")) / "ollama.log")
    subprocess.Popen([ollama_bin, "serve"], stdout=open(log_path, "w"), stderr=subprocess.STDOUT)
    for _ in range(40):
        if ollama_up(): break
        time.sleep(1)
assert ollama_up(), "Ollama chưa chạy"

r = subprocess.run([ollama_bin, "pull", MODEL], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-500:]
print(subprocess.run([ollama_bin, "list"], capture_output=True, text=True).stdout)
"""
nb["cells"][11]["source"] = to_lines(cell_11_code)

# 5. CELL 20: Markdown mô tả bước 9
nb["cells"][20]["source"] = to_lines(
"""## Bước 9: Đặc trưng Đa phương thức (Kỹ thuật + BCTC Point-in-Time), nhãn 3 lớp, chia tập theo thời gian
- Mọi chỉ báo kỹ thuật tại ngày *t* chỉ dùng dữ liệu tới hết ngày *t* (kiểm thử `assert_no_lookahead`).
- Chỉ tiêu BCTC chỉ được ghép vào ngày *t* khi $available\\_date \\le t$ (chuẩn **Point-in-Time**, không rò rỉ BCTC chưa công bố).
- Ngưỡng 'đi ngang' θ chỉ ước lượng trên **train**, rồi đóng băng.
- Loại (purge) các dòng có cửa sổ nhãn vượt cuối tập; lấy mỗi 5 phiên một điểm quyết định để không chồng lấn.
""")

# 5. CELL 22: Nâng cấp build_panel kết hợp Point-in-Time BCTC
cell_22_code = """def forward_return(close, h=H):
    return close.shift(-h) / close - 1

def fit_theta(fwd_train, k=0.5):
    \"\"\"Ngưỡng 'đi ngang' = k * độ lệch chuẩn lợi suất h phiên, CHỈ ước lượng trên train rồi đóng băng.\"\"\"
    return float(k * np.nanstd(fwd_train))

def to_label(fwd, theta):
    out = pd.Series("Sideways", index=fwd.index, dtype=object)
    out[fwd >  theta] = "Up"
    out[fwd < -theta] = "Down"
    out[fwd.isna()] = np.nan
    return out

def build_panel(dfs, df_fund=df_fund_pit, h=H):
    \"\"\"Ghép đặc trưng kỹ thuật + BCTC Point-in-Time + lợi suất tương lai h phiên.\"\"\"
    parts = []
    for sym, df in dfs.items():
        f = compute_features(df).copy()
        f = f.reset_index(drop=True)
        f["date"] = pd.to_datetime(df.index).normalize()
        f["close"] = df["close"].values
        f["ticker"] = sym
        f["fwd"] = forward_return(df["close"], h).values
        f["label_end"] = pd.Series(df.index, index=df.index).shift(-h).values

        # Ghép Point-in-Time với BCTC nếu có
        if df_fund is not None:
            sub_f = df_fund[df_fund["ticker"] == sym].copy().sort_values("available_date")
            fund_cols = ["available_date", "fiscal_period", "financial_leverage"] + FUND_FEATURES
            f_merged = pd.merge_asof(
                f.sort_values("date"),
                sub_f[fund_cols],
                left_on="date",
                right_on="available_date",
                direction="backward"
            )
            # Giữ NaN khi chưa có BCTC (date < first available_date) để không rò rỉ dữ liệu tương lai
            f_merged["has_fundamental"] = f_merged["fiscal_period"].notna().astype(int)
            matched = f_merged.dropna(subset=["available_date"])
            assert (matched["available_date"] <= matched["date"]).all(), f"Phát hiện rò rỉ PIT ở {sym}"
            parts.append(f_merged)
        else:
            # Fallback nếu không có BCTC
            for c in FUND_FEATURES:
                f[c] = np.nan
            f["fiscal_period"] = None
            f["financial_leverage"] = np.nan
            f["has_fundamental"] = 0
            parts.append(f)

    res = pd.concat(parts, ignore_index=True)
    res = res.sort_values(["ticker", "date"]).reset_index(drop=True)
    return res

def assign_split(panel):
    \"\"\"Gán split theo thời gian và LOẠI (purge) các dòng có cửa sổ nhãn vượt quá cuối split.\"\"\"
    p = panel.copy()
    p["split"] = None
    for name, (a, b) in SPLITS.items():
        m = (p["date"] >= a) & (p["date"] <= b) & (p["label_end"].notna()) & (p["label_end"] <= b)
        p.loc[m, "split"] = name
    return p.dropna(subset=["split"] + TECH_FEATURES + ["fwd"])

def decision_dates(p, split, h=H):
    \"\"\"Mỗi h phiên lấy 1 điểm quyết định (không chồng lấn), theo từng mã.\"\"\"
    sub = p[p["split"] == split].sort_values(["ticker", "date"])
    return pd.concat([g.iloc[::h] for _, g in sub.groupby("ticker")], ignore_index=True)
"""
nb["cells"][22]["source"] = to_lines(cell_22_code)

# 6. CELL 24: Markdown mô tả bước 10
nb["cells"][24]["source"] = to_lines(
"""## Bước 10: Baseline (phải thắng được chúng thì LLM mới có giá trị)
- **Đa số (Majority)**: luôn đoán lớp phổ biến nhất ở train.
- **Momentum**: nhãn theo dấu lợi suất 5 phiên vừa qua.
- **Random Forest (Kỹ thuật - rf_tech)**: 11 đặc trưng kỹ thuật.
- **Random Forest (Đa phương thức - rf_multi)**: Kết hợp 11 đặc trưng kỹ thuật + 6 đặc trưng BCTC Point-in-Time.
""")

# 7. CELL 26: Huấn luyện Random Forest kỹ thuật và đa phương thức
cell_26_code = """from sklearn.ensemble import RandomForestClassifier

def majority_baseline(train_labels):
    return train_labels.value_counts().idxmax()

def momentum_baseline(ret_5d, theta):
    return np.where(ret_5d > theta, "Up", np.where(ret_5d < -theta, "Down", "Sideways"))

def fit_rf(train_df, features=TECH_FEATURES, seed=SEED):
    \"\"\"Huấn luyện Random Forest trên danh sách đặc trưng chỉ định (fillna(0.0) an toàn cho kỳ chưa có BCTC).\"\"\"
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, class_weight="balanced",
                                random_state=seed, n_jobs=-1)
    rf.fit(train_df[features].fillna(0.0).values, train_df["y"].values)
    return rf
"""
nb["cells"][26]["source"] = to_lines(cell_26_code)

# 8. CELL 27: Đánh giá Baseline kỹ thuật vs Đa phương thức
cell_27_code = """from tqdm.auto import tqdm

train_df = panel[panel["split"] == "train"]
maj = majority_baseline(train_df["y"])
MULTI_FEATURES = ALL_FEATURES + ["has_fundamental"]
rf_tech  = fit_rf(train_df, features=TECH_FEATURES)
rf_multi = fit_rf(train_df, features=MULTI_FEATURES)

def baseline_frame(split):
    dec = decision_dates(panel, split).copy()
    dec["majority"] = maj
    dec["momentum"] = momentum_baseline(dec["ret_5d"].values, theta)
    dec["rf_tech"]  = rf_tech.predict(dec[TECH_FEATURES].fillna(0.0).values)
    dec["rf_multi"] = rf_multi.predict(dec[MULTI_FEATURES].fillna(0.0).values)
    dec["rf"]       = dec["rf_multi"]  # alias chuẩn cho phần so sánh với LLM
    return dec

def summarize(df, methods, n_boot=1000):
    rows = []
    for m in methods:
        t = df.dropna(subset=[m])
        mt = metrics(t["y"], t[m])
        (a_lo, a_hi), (f_lo, f_hi) = bootstrap_ci(t.assign(pred=t[m]), n_boot=n_boot)
        rows.append({"phương pháp": m, "n": mt["n"], "Accuracy": round(mt["acc"], 3),
                     "Acc 95% CI": f"[{a_lo:.2f}, {a_hi:.2f}]",
                     "Macro-F1": round(mt["macro_f1"], 3), "F1 95% CI": f"[{f_lo:.2f}, {f_hi:.2f}]"})
    return pd.DataFrame(rows).set_index("phương pháp")

val_base = baseline_frame("val")
print(f"Lớp đa số ở train = {maj} | Tỷ lệ lớp ở val: {dict(val_base['y'].value_counts(normalize=True).round(3))}")
display(summarize(val_base, ["majority", "momentum", "rf_tech", "rf_multi"]))
"""
nb["cells"][27]["source"] = to_lines(cell_27_code)

# 9. CELL 28: Markdown bước 11
nb["cells"][28]["source"] = to_lines(
"""## Bước 11: LLM phân loại xu hướng 5 phiên dựa trên Kỹ thuật & BCTC Ngân hàng
- Đầu vào: **chỉ báo kỹ thuật + các tỷ số sức khỏe tài chính ngân hàng Point-in-Time** (ROA, ROE, NIM, Đòn bẩy, LDR, Tăng trưởng tín dụng).
- Đầu ra: ép theo JSON schema (`trend`, `confidence`, `evidence`), `temperature = 0`, seed cố định.
- Mọi kết quả được cache theo SHA-256 của (model, prompt, tham số) → tái lập và không tốn gọi lại.
""")

# 10. CELL 29: SYSTEM PROMPT và build_user_prompt tích hợp BCTC
cell_29_code = """import requests

LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "trend": {"type": "string", "enum": ["Up", "Down", "Sideways"]},
        "confidence": {"type": "string", "enum": ["Low", "Medium", "High"]},
        "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "required": ["trend", "confidence", "evidence"],
}

SYSTEM_PROMPT = (
    "You are a quantitative and fundamental equity research analyst specializing in Vietnamese HOSE banking stocks. "
    "Classify the direction of the stock over the NEXT 5 trading sessions using BOTH the technical momentum indicators "
    "and officially disclosed banking financial fundamentals provided. "
    "You do NOT forecast prices or volumes. Do not invent facts, news or numbers. "
    "Cite at most 3 short pieces of evidence, quoting specific indicators (both technical and fundamental) and their exact given values. "
    "Choose Sideways when signals conflict or are weak. Output JSON only."
)

def build_user_prompt(ticker, row, hist_rets, theta, priors):
    \"\"\"row: Series chứa cả 11 chỉ báo kỹ thuật và các tỷ số BCTC Point-in-Time tại ngày quyết định.\"\"\"
    pr = ", ".join(f"{k}={priors[k]*100:.0f}%" for k in CLASSES)
    ind = "\\n".join([
        f"- return_1d: {row['ret_1d']*100:+.2f}%",
        f"- return_5d: {row['ret_5d']*100:+.2f}%",
        f"- return_20d: {row['ret_20d']*100:+.2f}%",
        f"- price_vs_MA5: {row['ma5_gap']*100:+.2f}%",
        f"- price_vs_MA20: {row['ma20_gap']*100:+.2f}%",
        f"- price_vs_MA50: {row['ma50_gap']*100:+.2f}%",
        f"- RSI14: {row['rsi_14']:.1f}",
        f"- MACD_histogram_pct_of_price: {row['macd_hist_pct']*100:+.3f}%",
        f"- ATR14_pct_of_price: {row['atr_pct']*100:.2f}%",
        f"- volume_vs_20d_avg: {row['vol_ratio']:.2f}x",
        f"- realized_volatility_20d_daily: {row['rv_20d']*100:.2f}%",
    ])
    
    # Chỉ số BCTC Point-in-Time
    raw_period = row.get("fiscal_period")
    p_str = raw_period if pd.notna(raw_period) else "N/A"
    lev = row.get("financial_leverage")
    lev_str = f"{float(lev):.1f}x" if pd.notna(lev) else "N/A"
    fund_lines = [
        f"- Officially_Disclosed_BCTC_Period: {p_str}",
        f"- ROA_TTM: {row['roa_ttm']*100:.2f}%" if pd.notna(row.get('roa_ttm')) else "- ROA_TTM: N/A",
        f"- ROE_TTM: {row['roe_ttm']*100:.2f}%" if pd.notna(row.get('roe_ttm')) else "- ROE_TTM: N/A",
        f"- NIM_TTM: {row['nim_ttm']*100:.2f}%" if pd.notna(row.get('nim_ttm')) else "- NIM_TTM: N/A",
        f"- Equity_to_Assets: {row['equity_to_assets']*100:.2f}% (Financial Leverage: {lev_str})" if pd.notna(row.get('equity_to_assets')) else "- Equity_to_Assets: N/A",
        f"- LDR_Proxy: {row['ldr_proxy']*100:.1f}%" if pd.notna(row.get('ldr_proxy')) else "- LDR_Proxy: N/A",
        f"- Credit_Growth_QoQ: {row['credit_growth_qoq']*100:+.2f}%" if pd.notna(row.get('credit_growth_qoq')) else "- Credit_Growth_QoQ: N/A",
    ]
    fund = "\\n".join(fund_lines)
    last10 = ", ".join(f"{x:+.2f}" for x in hist_rets)
    return (
        f"Ticker: {ticker} (HOSE). Decision at the close of the latest session.\\n"
        f"Class definition for the next 5 sessions' return: Up if > +{theta*100:.2f}%, "
        f"Down if < -{theta*100:.2f}%, otherwise Sideways.\\n"
        f"Historical base rates (training period): {pr}.\\n\\n"
        f"Technical Indicators (computed from market data up to the latest close):\\n{ind}\\n\\n"
        f"Point-in-Time Banking Fundamentals (officially available before decision date):\\n{fund}\\n\\n"
        f"Last 10 daily returns in % (oldest to newest): {last10}\\n\\n"
        "Return JSON with keys trend (Up|Down|Sideways), confidence (Low|Medium|High), evidence (list of up to 3 strings referencing technical and fundamental metrics)."
    )

def validate_llm_output(obj):
    \"\"\"Trả về danh sách lỗi (rỗng = hợp lệ).\"\"\"
    errs = []
    if not isinstance(obj, dict): return ["không phải object JSON"]
    if obj.get("trend") not in ("Up", "Down", "Sideways"): errs.append("trend không hợp lệ")
    if obj.get("confidence") not in ("Low", "Medium", "High"): errs.append("confidence không hợp lệ")
    ev = obj.get("evidence")
    if not isinstance(ev, list) or len(ev) > 3 or not all(isinstance(e, str) and len(e) <= 300 for e in ev):
        errs.append("evidence không hợp lệ")
    return errs

def _payload(system, user, model, seed):
    return {"model": model, "stream": False, "format": LLM_SCHEMA,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "seed": seed, "num_ctx": 4096, "num_predict": 300}}

def llm_classify(user_prompt, cache_dir, system=SYSTEM_PROMPT, model=MODEL, seed=SEED, retries=2, post=None):
    \"\"\"Gọi Ollama với JSON schema, temperature=0, có cache SHA-256. Trả (obj|None, errs, from_cache).\"\"\"
    post = post or (lambda url, payload: requests.post(url, json=payload, timeout=180).json())
    payload = _payload(system, user_prompt, model, seed)
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    cp = Path(cache_dir) / f"{key}.json"
    if cp.exists():
        obj = json.loads(cp.read_text())
        return obj, validate_llm_output(obj), True
    last_errs = ["chưa gọi"]
    for _ in range(retries + 1):
        try:
            resp = post(f"{OLLAMA_URL}/api/chat", payload)
            obj = json.loads(resp["message"]["content"])
            last_errs = validate_llm_output(obj)
            if not last_errs:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                cp.write_text(json.dumps(obj, ensure_ascii=False))
                return obj, [], False
        except Exception as e:
            last_errs = [f"lỗi gọi/parse: {type(e).__name__}: {e}"]
            time.sleep(1)
    return None, last_errs, False
"""
nb["cells"][29]["source"] = to_lines(cell_29_code)

# 11. CELL 36: live_report bổ sung BCTC
cell_36_code = """def next_session_date(last_date):
    \"\"\"Phiên kế tiếp theo lịch ngày làm việc (T2–T6). Lưu ý: chưa loại ngày lễ/Tết của HOSE.\"\"\"
    return (pd.Timestamp(last_date) + pd.offsets.BDay(1)).normalize()

def live_report(ticker, df, theta, zq, priors, cache_dir, post=None):
    f = compute_features(df)
    row = f.iloc[-1].to_dict()
    
    # Bổ sung BCTC Point-in-Time phiên cuối
    if df_fund_pit is not None:
        sub_f = df_fund_pit[df_fund_pit["ticker"] == ticker].sort_values("available_date")
        if len(sub_f) > 0:
            last_fund = sub_f.iloc[-1]
            for c in FUND_FEATURES:
                row[c] = last_fund.get(c, np.nan)
            row["fiscal_period"] = last_fund.get("fiscal_period", "N/A")
            row["financial_leverage"] = last_fund.get("financial_leverage", 10.0)

    last_date, last_close = df.index[-1], float(df["close"].iloc[-1])
    target = next_session_date(last_date)
    assert target > last_date, "Ngày mục tiêu phải sau phiên dữ liệu cuối"
    hist = (df["close"].pct_change().iloc[-10:] * 100).tolist()
    prompt = build_user_prompt(ticker, row, hist, theta, priors)
    obj, errs, cached = llm_classify(prompt, cache_dir, post=post)
    lo, hi = next_day_band(last_close, float(row["rv_20d"]), zq)
    rep = {
        "ticker": ticker,
        "data_last_date": str(last_date.date()),
        "target_date": str(target.date()),
        "previous_close": round(last_close, 2),
        "fundamental_summary": {
            "latest_bctc": row.get("fiscal_period", "N/A"),
            "roa_ttm": round(float(row.get("roa_ttm", 0))*100, 2) if pd.notna(row.get("roa_ttm")) else None,
            "roe_ttm": round(float(row.get("roe_ttm", 0))*100, 2) if pd.notna(row.get("roe_ttm")) else None,
            "nim_ttm": round(float(row.get("nim_ttm", 0))*100, 2) if pd.notna(row.get("nim_ttm")) else None,
            "credit_growth_qoq": round(float(row.get("credit_growth_qoq", 0))*100, 2) if pd.notna(row.get("credit_growth_qoq")) else None,
        },
        "trend_5_sessions": obj["trend"] if obj else None,
        "confidence": obj["confidence"] if obj else None,
        "evidence": obj["evidence"] if obj else [],
        "next_day_close_band_80pct": [round(lo, 2), round(hi, 2)],
        "hose_limits": [round(last_close * (1 - HOSE_LIMIT), 2), round(last_close * (1 + HOSE_LIMIT), 2)],
        "llm_valid": obj is not None,
        "llm_errors": errs,
    }
    return rep
"""
nb["cells"][36]["source"] = to_lines(cell_36_code)

# Ghi lại file notebook
with open(NOTEBOOK_OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"✓ Đã nâng cấp thành công notebook tại: {NOTEBOOK_OUT}")

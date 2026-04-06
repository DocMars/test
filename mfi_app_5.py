import streamlit as st
import pandas as pd
import yfinance as yf
import ta
import plotly.graph_objects as go
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path
import io

st.set_page_config(page_title="MFI Backtester", page_icon="📈", layout="wide")
st.title("📈 MFI Backtester – Xetra Aktien")

# ============================================================
# CACHE
# ============================================================
CACHE_DIR      = Path("ticker_cache")
SKIP_LIST_FILE = CACHE_DIR / "_skip_list.csv"
CACHE_DIR.mkdir(exist_ok=True)

def cache_path(ticker):
    return CACHE_DIR / f"{ticker.replace('/','_').replace(chr(92),'_')}.csv"

def is_cache_fresh(path, days):
    if not path.exists(): return False
    return (datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)) < timedelta(days=days)

def load_skip_list():
    if not SKIP_LIST_FILE.exists(): return {}
    df = pd.read_csv(SKIP_LIST_FILE, index_col=0, parse_dates=["last_attempt"])
    return dict(zip(df.index, df["last_attempt"]))

def is_skipped(ticker, skip_list, days):
    if ticker not in skip_list: return False
    return (datetime.now() - pd.Timestamp(skip_list[ticker]).to_pydatetime()) < timedelta(days=days)

def add_to_skip_list(ticker, skip_list):
    skip_list[ticker] = datetime.now()
    pd.DataFrame({"last_attempt": list(skip_list.values())},
                 index=list(skip_list.keys())).rename_axis("ticker").to_csv(SKIP_LIST_FILE)

def load_ticker(ticker, cache_max_age, skip_list):
    path = cache_path(ticker)
    if is_cache_fresh(path, cache_max_age):
        df = pd.read_csv(path, index_col=0)
        # Index explizit als Datetime parsen und ungültige Werte (z.B. 1970) filtern
        df.index = pd.to_datetime(df.index, errors="coerce")
        df = df[df.index.notna()]
        df = df[df.index.year >= 2000]   # alles vor 2000 ist ein Parsing-Artefakt
        return df if (not df.empty and len(df) >= 250) else None
    try:
        df = yf.Ticker(ticker).history(period="3y")
    except Exception:
        add_to_skip_list(ticker, skip_list); return None
    if df.empty or len(df) < 250:
        add_to_skip_list(ticker, skip_list); return None
    df.index = df.index.tz_localize(None)
    df.to_csv(path)
    return df

# ============================================================
# SZENARIEN
# Tupel: (name, pfx, bmode, vol_f, mfi_t, mfi_w, rsi_t, sma_f, hammer_t, w52_min,
#         sl_pct, tp_pct, consec_down, gap_down_pct, ma_dist_pct, ma_dist_win, rs_min)
#   hammer_t    : min. Docht-Ratio (Close-Low)/(High-Low), None = kein Filter
#   w52_min     : min. Abstand vom 52w-Tief in %, None = kein Filter
#   sl_pct      : Stop-Loss in % unter Entry-Open, None = kein SL
#   tp_pct      : Take-Profit in % über Setup-High, None = reiner Breakout
#   consec_down : min. aufeinanderfolgende Verlust-Tage vor Signal, None = kein Filter
#   gap_down_pct: min. Abwärts-Gap in % am Signal-Tag, None = kein Filter
#   ma_dist_pct : Kurs muss mind. X% unter MA liegen, None = kein Filter
#   ma_dist_win : MA-Fenster für ma_dist (20 oder 50)
#   rs_min      : min. Relative Stärke vs. DAX (20T), z.B. 0.5 = Aktie fiel halb so stark
# ============================================================
def build_scenarios(vol_options, mfi_thresholds, mfi_windows, rsi_thresholds,
                    use_sma_filter, breakout_modes,
                    hammer_thresholds, w52_thresholds, sl_pcts, tp_pcts,
                    consec_downs, gap_down_pcts, ma_dist_pcts, ma_dist_wins, rs_mins,
                    time_exits, atr_maxes, trail_pcts,
                    breadth_mins, use_trend60_bool,
                    sma_sweep_active=False):
    scenarios = []
    sma_modes       = ([True, False] if use_sma_filter else [False])
    rsi_modes       = rsi_thresholds  if rsi_thresholds  else [None]
    hammer_modes    = hammer_thresholds if hammer_thresholds else [None]
    w52_modes       = w52_thresholds  if w52_thresholds  else [None]
    sl_modes        = sl_pcts         if sl_pcts         else [None]
    tp_modes        = tp_pcts         if tp_pcts         else [None]
    consec_modes    = consec_downs     if consec_downs    else [None]
    gap_modes       = gap_down_pcts   if gap_down_pcts   else [None]
    ma_dist_modes   = [(p, w) for p in (ma_dist_pcts or [None])
                                for w in (ma_dist_wins or [20])] if ma_dist_pcts else [(None, 20)]
    rs_modes        = rs_mins         if rs_mins         else [None]
    time_modes      = time_exits      if time_exits      else [None]
    atr_modes       = atr_maxes       if atr_maxes       else [None]
    trail_modes     = trail_pcts      if trail_pcts      else [None]
    breadth_modes   = ([None] + breadth_mins) if breadth_mins else [None]
    trend60_modes   = [False, True] if use_trend60_bool else [False]

    for (vol_f, mfi_t, mfi_w, rsi_t, sma_f, (bmode, blabel),
         hammer_t, w52_min, sl_pct, tp_pct,
         consec_d, gap_d, (ma_dist_p, ma_dist_w), rs_min, time_exit, atr_max, trail_pct,
         breadth_min, use_trend60, div_win, bb_dev) in product(
            vol_options, mfi_thresholds, mfi_windows, rsi_modes,
            sma_modes, breakout_modes, hammer_modes, w52_modes, sl_modes, tp_modes,
            consec_modes, gap_modes, ma_dist_modes, rs_modes, time_modes, atr_modes, trail_modes,
            breadth_modes, trend60_modes, div_modes, bb_modes):

        parts = [f"Vol>{vol_f}×", f"MFI{mfi_w}<{mfi_t}"]
        if rsi_t      is not None: parts.append(f"RSI<{rsi_t}")
        if sma_f:                  parts.append("SMA✓")
        elif sma_sweep_active:     parts.append("SMA–")
        if hammer_t   is not None: parts.append(f"Hammer>{int(hammer_t*100)}%")
        if w52_min    is not None: parts.append(f"52w>{w52_min}%")
        if consec_d   is not None: parts.append(f"Red≥{consec_d}")
        if gap_d      is not None: parts.append(f"Gap↓>{gap_d}%")
        if ma_dist_p  is not None: parts.append(f"MA{ma_dist_w}↓>{ma_dist_p}%")
        if rs_min     is not None: parts.append(f"RS>{rs_min}")
        parts.append(blabel)
        if tp_pct    is not None: parts.append(f"TP+{tp_pct}%")
        if sl_pct    is not None: parts.append(f"SL-{sl_pct}%")
        if time_exit is not None: parts.append(f"Exit≤{time_exit}T")
        if atr_max   is not None: parts.append(f"ATR<{atr_max}%")
        if trail_pct   is not None: parts.append(f"Trail-{trail_pct}%")
        if breadth_min is not None: parts.append(f"Breadth>{breadth_min}%")
        if use_trend60:                 parts.append("T60↑")
        name = " | ".join(parts)

        pfx = (f"V{str(vol_f).replace('.','')}_M{mfi_t}w{mfi_w}_"
               f"R{rsi_t or 'x'}_S{'1' if sma_f else '0'}_"
               f"H{int(hammer_t*100) if hammer_t else 'x'}_"
               f"W{w52_min or 'x'}_SL{sl_pct or 'x'}_TP{tp_pct or 'x'}_"
               f"CD{consec_d or 'x'}_GD{gap_d or 'x'}_"
               f"MD{ma_dist_p or 'x'}w{ma_dist_w}_RS{rs_min or 'x'}_"
               f"TE{time_exit or 'x'}_ATR{atr_max or 'x'}_TR{trail_pct or 'x'}_"
               f"MB{breadth_min or 'x'}_T60{'1' if use_trend60 else '0'}_{bmode[0].upper()}_")
        scenarios.append((name, pfx, bmode, vol_f, mfi_t, mfi_w,
                          rsi_t, sma_f, hammer_t, w52_min, sl_pct, tp_pct,
                          consec_d, gap_d, ma_dist_p, ma_dist_w, rs_min, time_exit, atr_max, trail_pct,
                          breadth_min, use_trend60, div_win, bb_dev))
    return scenarios

# ============================================================
# BACKTEST
# ============================================================
def run_backtest(tickers, scenarios, max_hold_days, sma_window,
                 cache_max_age, progress_bar, status_text, dax_df=None,
                 breadth_df=None):

    needed_mfi   = sorted({s[5] for s in scenarios})
    needed_rsi   = sorted({s[6] for s in scenarios if s[6] is not None})
    need_sma     = any(s[7] for s in scenarios)
    need_w52     = any(s[9] for s in scenarios)
    need_consec  = any(s[12] for s in scenarios)
    need_gap     = any(s[13] for s in scenarios)
    need_ma_dist = any(s[14] for s in scenarios)
    need_rs      = any(s[16] for s in scenarios)
    need_atr      = any(s[18] for s in scenarios)
    need_breadth  = any(s[20] for s in scenarios)
    need_trend60  = any(s[21] for s in scenarios)
    need_div      = any(s[22] for s in scenarios)
    need_bb       = any(s[23] for s in scenarios)
    ma_windows   = sorted({s[15] for s in scenarios if s[14] is not None}) or [20]

    skip_list  = load_skip_list()
    sheet_data = []
    total      = len(tickers)

    # Marktbreite vorberechnen: Anteil Ticker über MA20 pro Tag
    breadth_series = None
    if need_breadth:
        status_text.text("📊 Berechne Marktbreite...")
        above_ma20 = {}  # {date: [1/0, 1/0, ...]}
        for t in tickers:
            if is_skipped(t, skip_list, cache_max_age): continue
            try:
                df_b = load_ticker(t, cache_max_age, skip_list)
                if df_b is None: continue
                ma20_b = df_b["Close"].rolling(20).mean()
                above  = (df_b["Close"] > ma20_b).astype(int)
                for date, val in above.items():
                    d = pd.Timestamp(date).normalize()
                    if d not in above_ma20: above_ma20[d] = []
                    above_ma20[d].append(val)
            except Exception:
                continue
        if above_ma20:
            breadth_series = pd.Series(
                {d: sum(v)/len(v)*100 for d, v in above_ma20.items()}
            ).sort_index()

    for idx, ticker in enumerate(tickers):
        status_text.text(f"⏳ {ticker} ({idx+1}/{total})")
        progress_bar.progress((idx + 1) / total)
        if is_skipped(ticker, skip_list, cache_max_age):
            continue
        try:
            df = load_ticker(ticker, cache_max_age, skip_list)
            if df is None: continue

            # Indikatoren
            for w in needed_mfi:
                df[f"MFI{w}"] = ta.volume.money_flow_index(
                    df["High"], df["Low"], df["Close"], df["Volume"], window=w, fillna=False)
            for r in needed_rsi:
                df[f"RSI{r}"] = ta.momentum.rsi(df["Close"], window=14, fillna=False)
            if need_div and not needed_rsi:
                df["RSI14"] = ta.momentum.rsi(df["Close"], window=14, fillna=False)
            if need_sma:
                df["SMA"] = df["Close"].rolling(sma_window).mean()
            if need_w52:
                df["Low52w"] = df["Low"].rolling(252).min()
            df["Vol20"]       = df["Volume"].rolling(20).mean()
            df["CandleRange"]  = df["High"] - df["Low"]
            if need_trend60:
                df["Close60ago"] = df["Close"].shift(60)
                df["Trend60up"]  = (df["Close"] > df["Close60ago"]).astype(int)
            if need_div:
                # Für jedes benötigte Divergenz-Fenster RSI-Shift berechnen
                div_wins_needed = sorted({s[22] for s in scenarios if s[22] is not None})
                for dw in div_wins_needed:
                    rsi_col_div = f"RSI{rsi_t}" if rsi_t else "RSI14"
                    # RSI14 immer berechnen wenn Divergenz genutzt wird
                    if "RSI14" not in df.columns:
                        df["RSI14"] = ta.momentum.rsi(df["Close"], window=14, fillna=False)
                    df[f"RSI14_{dw}ago"]   = df["RSI14"].shift(dw)
                    df[f"Close_{dw}ago"]   = df["Close"].shift(dw)
                    # Divergenz: Close tiefer UND RSI höher als vor dw Tagen
                    df[f"Div_{dw}"] = (
                        (df["Close"] < df[f"Close_{dw}ago"]) &
                        (df["RSI14"] > df[f"RSI14_{dw}ago"])
                    ).astype(int)
            if need_trend60:
                df["Close60ago"] = df["Close"].shift(60)
                df["Trend60pct"] = (df["Close"] - df["Close60ago"]) / df["Close60ago"] * 100
            if need_atr:
                atr_ind = ta.volatility.AverageTrueRange(
                    df["High"], df["Low"], df["Close"], window=14, fillna=False)
                df["ATR14"]    = atr_ind.average_true_range()
                df["ATR14pct"] = df["ATR14"] / df["Close"] * 100
            if need_bb:
                # Bollinger Bands mit Fenster 20, verschiedene Standardabweichungen
                bb_wins_needed = sorted({s[23] for s in scenarios if s[23] is not None})
                for dev in bb_wins_needed:
                    bb = ta.volatility.BollingerBands(
                        df["Close"], window=20, window_dev=dev, fillna=False)
                    df[f"BB_lower_{dev}"] = bb.bollinger_lband()
                    # Abstand: (Close - BB_lower) / BB_lower * 100 (negativ = unter Band)
                    df[f"BB_dist_{dev}"]  = (df["Close"] - df[f"BB_lower_{dev}"]) / df[f"BB_lower_{dev}"] * 100
            df["PrevClose"]    = df["Close"].shift(1)
            # Gap: (Open - PrevClose) / PrevClose
            df["GapPct"]       = (df["Open"] - df["PrevClose"]) / df["PrevClose"] * 100
            # Aufeinanderfolgende Verlust-Tage (rote Kerzen)
            if need_consec:
                df["RedDay"] = (df["Close"] < df["Open"]).astype(int)
                # Laufende Summe rückwärts – wie viele aufeinanderfolgende rote Tage vor diesem Tag
                consec = []
                count  = 0
                for val in df["RedDay"]:
                    if val == 1: count += 1
                    else:        count = 0
                    consec.append(count)
                df["ConsecDown"] = consec
            # MA-Abstand
            for w in ma_windows:
                df[f"MA{w}"] = df["Close"].rolling(w).mean()
                df[f"MADist{w}"] = (df["Close"] - df[f"MA{w}"]) / df[f"MA{w}"] * 100
            # Relative Stärke vs. DAX (20-Tage-Rendite)
            if need_rs and dax_df is not None:
                df["RS20"] = (
                    (df["Close"] / df["Close"].shift(20) - 1) /
                    (dax_df["Close"].reindex(df.index, method="ffill") /
                     dax_df["Close"].shift(20).reindex(df.index, method="ffill") - 1)
                ).replace([float("inf"), float("-inf")], float("nan"))

            # Alle Szenario-Spalten auf einmal anlegen
            scols = {}
            for _, pfx, *_ in scenarios:
                scols[f"{pfx}Setup"]      = 0
                scols[f"{pfx}Success"]    = 0
                scols[f"{pfx}Invalidated"]= 0
                scols[f"{pfx}Hold_Days"]  = 0
                scols[f"{pfx}Entry_Open"] = float("nan")
                scols[f"{pfx}Exit_Type"]  = ""   # "TP", "SL", "Timeout", "Invalidated"
            df = pd.concat([df, pd.DataFrame(scols, index=df.index)], axis=1)

            for (name, pfx, bmode, vol_f, mfi_t, mfi_w,
                 rsi_t, sma_f, hammer_t, w52_min, sl_pct, tp_pct,
                 consec_d, gap_d, ma_dist_p, ma_dist_w, rs_min, time_exit, atr_max, trail_pct,
                 breadth_min, use_trend60, div_win, bb_dev) in scenarios:

                mfi_col = f"MFI{mfi_w}"
                rsi_col = f"RSI{rsi_t}" if rsi_t is not None else None

                i = 0
                while i < len(df) - 2:
                    row = df.iloc[i]

                    # ── Einstiegsfilter ──
                    if pd.isna(row[mfi_col]):         i += 1; continue
                    mfi_ok = row[mfi_col] < mfi_t
                    vol_ok = row["Volume"] > vol_f * row["Vol20"]
                    rsi_ok = (row[rsi_col] < rsi_t) if rsi_col else True
                    sma_ok = (("SMA" in df.columns) and pd.notna(row.get("SMA")) and row["Close"] > row["SMA"]) if sma_f else True

                    # Hammer: unterer Docht = Close-Low, muss > hammer_t * Range sein
                    if hammer_t is not None:
                        rng = row["CandleRange"]
                        hammer_ok = (rng > 0) and ((row["Close"] - row["Low"]) / rng >= hammer_t)
                    else:
                        hammer_ok = True

                    # 52w-Abstand
                    if w52_min is not None and not pd.isna(row.get("Low52w", float("nan"))):
                        w52_ok = row["Close"] >= row["Low52w"] * (1 + w52_min / 100)
                    else:
                        w52_ok = True

                    # Aufeinanderfolgende Verlust-Tage
                    if consec_d is not None and "ConsecDown" in df.columns:
                        consec_ok = row.get("ConsecDown", 0) >= consec_d
                    else:
                        consec_ok = True

                    # Abwärts-Gap (Gap muss negativ sein, d.h. Lücke nach unten)
                    if gap_d is not None and "GapPct" in df.columns:
                        gv = row.get("GapPct", 0)
                        gap_ok = pd.notna(gv) and gv <= -gap_d
                    else:
                        gap_ok = True

                    # MA-Abstand (Kurs unter MA)
                    if ma_dist_p is not None:
                        dist_col = f"MADist{ma_dist_w}"
                        if dist_col in df.columns:
                            dv = row.get(dist_col, 0)
                            ma_dist_ok = pd.notna(dv) and dv <= -ma_dist_p
                        else:
                            ma_dist_ok = True
                    else:
                        ma_dist_ok = True

                    # Relative Stärke vs. DAX
                    if rs_min is not None and "RS20" in df.columns:
                        rv = row.get("RS20", float("nan"))
                        rs_ok = pd.notna(rv) and rv >= rs_min
                    else:
                        rs_ok = True

                    # ATR-Filter: relative Volatilität unter Schwelle
                    if atr_max is not None and "ATR14pct" in df.columns:
                        av = row.get("ATR14pct", float("nan"))
                        atr_ok = pd.notna(av) and av < atr_max
                    else:
                        atr_ok = True

                    # Marktbreite-Filter
                    if breadth_min is not None and breadth_df is not None:
                        date_key = df.index[i].normalize()
                        bval = breadth_df.get(date_key, float("nan"))
                        breadth_ok = pd.notna(bval) and bval >= breadth_min
                    else:
                        breadth_ok = True

                    # 60-Tage-Trendfilter
                    if use_trend60 and "Trend60up" in df.columns:
                        trend60_ok = row.get("Trend60up", 0) == 1
                    else:
                        trend60_ok = True

                    # RSI-Divergenz-Filter
                    if div_win is not None and f"Div_{div_win}" in df.columns:
                        div_ok = df.iloc[i].get(f"Div_{div_win}", 0) == 1
                    else:
                        div_ok = True

                    # Bollinger-Band-Filter: Kurs unter unterem Band
                    if bb_dev is not None and f"BB_dist_{bb_dev}" in df.columns:
                        bv = row.get(f"BB_dist_{bb_dev}", float("nan"))
                        bb_ok = pd.notna(bv) and bv < 0   # negativ = unter dem Band
                    else:
                        bb_ok = True

                    if not (mfi_ok and vol_ok and rsi_ok and sma_ok and hammer_ok
                            and w52_ok and consec_ok and gap_ok and ma_dist_ok
                            and rs_ok and atr_ok and breadth_ok and trend60_ok
                            and div_ok and bb_ok):
                        i += 1; continue

                    setup_high  = row["High"]
                    start_idx   = i
                    entry_idx   = i + 1
                    entry_open  = df.iloc[entry_idx]["Open"]
                    sl_level    = (entry_open * (1 - sl_pct / 100)) if sl_pct else None
                    tp_level    = (setup_high * (1 + tp_pct / 100)) if tp_pct else setup_high

                    df.at[df.index[start_idx], f"{pfx}Entry_Open"] = entry_open
                    j = i + 2
                    exit_type    = "Timeout"
                    trail_level  = None   # wird gesetzt sobald Trailing-Stop aktiv
                    highest_close = entry_open  # höchster Close seit Einstieg

                    while j < len(df):
                        days_held = j - entry_idx
                        if days_held > max_hold_days:
                            break

                        jrow = df.iloc[j]

                        # Trailing Stop aktualisieren
                        if trail_pct is not None:
                            if jrow["Close"] > highest_close:
                                highest_close = jrow["Close"]
                            trail_level = highest_close * (1 - trail_pct / 100)
                            # Trailing Stop greift wenn Low unter trail_level
                            if jrow["Low"] <= trail_level and highest_close > entry_open:
                                if entry_open > 0:
                                    exit_price = trail_level
                                    df.at[df.index[start_idx], f"{pfx}Exit_Return"] =                                         (exit_price - entry_open) / entry_open * 100
                                    # Erfolg wenn trail_level > setup_high
                                    if exit_price > setup_high:
                                        df.at[df.index[start_idx], f"{pfx}Success"]   = 1
                                        df.at[df.index[start_idx], f"{pfx}Hold_Days"] = days_held
                                exit_type = "TrailStop"
                                break

                        # Zeit-basierter Exit: nach X Tagen zum Close verkaufen
                        if time_exit is not None and days_held >= time_exit:
                            if entry_open > 0:
                                df.at[df.index[start_idx], f"{pfx}Exit_Return"] =                                     (jrow["Close"] - entry_open) / entry_open * 100
                            # Erfolg wenn Close > Setup-High, sonst Misserfolg
                            if jrow["Close"] > setup_high:
                                df.at[df.index[start_idx], f"{pfx}Success"]   = 1
                                df.at[df.index[start_idx], f"{pfx}Hold_Days"] = days_held
                            exit_type = "TimeExit"
                            break

                        # Stop-Loss (prüfe Low des Tages)
                        if sl_level and jrow["Low"] <= sl_level:
                            if entry_open > 0:
                                df.at[df.index[start_idx], f"{pfx}Exit_Return"] =                                     (sl_level - entry_open) / entry_open * 100
                            exit_type = "SL"
                            break

                        # Neues MFI-Signal → Invalidierung
                        if not pd.isna(jrow[mfi_col]) and jrow[mfi_col] < mfi_t:
                            df.at[df.index[start_idx], f"{pfx}Invalidated"] = 1
                            exit_type = "Invalidated"
                            break

                        # Breakout / Take-Profit
                        breakout = (jrow["Low"] > setup_high if bmode == "low"
                                    else jrow["Close"] > tp_level)
                        if breakout:
                            df.at[df.index[start_idx], f"{pfx}Success"]   = 1
                            df.at[df.index[start_idx], f"{pfx}Hold_Days"] = days_held
                            if entry_open > 0:
                                df.at[df.index[start_idx], f"{pfx}Exit_Return"] =                                     (jrow["Close"] - entry_open) / entry_open * 100
                            exit_type = "TP"
                            break

                        j += 1

                    # Rendite bei Misserfolg: Close des letzten Tages vs. Entry-Open
                    if exit_type in ("Invalidated", "Timeout") and entry_open > 0:
                        exit_j = min(j, len(df) - 1)
                        df.at[df.index[start_idx], f"{pfx}Exit_Return"] =                             (df.iloc[exit_j]["Close"] - entry_open) / entry_open * 100
                    df.at[df.index[start_idx], f"{pfx}Setup"]     = 1
                    df.at[df.index[start_idx], f"{pfx}Hold_Days"] = min(j - entry_idx, max_hold_days)
                    df.at[df.index[start_idx], f"{pfx}Exit_Type"] = exit_type
                    i = j

            df["Ticker"] = ticker
            df["Datum"]  = df.index   # Datum explizit als Spalte sichern vor concat
            sheet_data.append(df)

        except Exception as e:
            st.warning(f"⚠️ Fehler bei {ticker}: {e}")

    return pd.concat(sheet_data, ignore_index=True) if sheet_data else pd.DataFrame()


def build_summary(all_data, scenarios):
    rows = []
    for (name, pfx, bmode, vol_f, mfi_t, mfi_w,
         rsi_t, sma_f, hammer_t, w52_min, sl_pct, tp_pct,
         consec_d, gap_d, ma_dist_p, ma_dist_w, rs_min, time_exit, atr_max, trail_pct,
         breadth_min, use_trend60, div_win, bb_dev) in scenarios:
        s = all_data[all_data[f"{pfx}Setup"] == 1]
        base = {
            "Szenario": name, "Breakout": bmode,
            "Vol-Faktor": vol_f, "MFI-Schwelle": mfi_t, "MFI-Fenster": mfi_w,
            "RSI-Filter": rsi_t or "–", "SMA-Filter": "✓" if sma_f else "–",
            "Hammer": f">{int(hammer_t*100)}%" if hammer_t else "–",
            "52w-Abstand": f">{w52_min}%" if w52_min else "–",
            "Stop-Loss": f"-{sl_pct}%" if sl_pct else "–",
            "Take-Profit": f"+{tp_pct}%" if tp_pct else "Breakout",
            "Rote Tage": f"≥{consec_d}" if consec_d else "–",
            "Gap↓": f">{gap_d}%" if gap_d else "–",
            "MA-Abstand": f"MA{ma_dist_w}↓>{ma_dist_p}%" if ma_dist_p else "–",
            "Rel.Stärke": f">{rs_min}" if rs_min else "–",
            "Zeit-Exit": f"≤{time_exit}T" if time_exit else "–",
            "ATR-Max": f"<{atr_max}%" if atr_max else "–",
            "Trail-SL":    f"-{trail_pct}%" if trail_pct else "–",
            "Marktbreite": f">{breadth_min}%" if breadth_min else "–",
            "T60-Trend":   "✓" if use_trend60 else "–",
            "Boll.Band":   f"<{bb_dev}σ" if bb_dev else "–",
        }
        if len(s) == 0:
            rows.append({**base, "Setups": 0, "Erfolge": 0, "Invalidiert": 0,
                         "SL-Exits": 0, "Erfolgsquote": None, "Ø Haltedauer": None,
                         "Ø Gewinn %": None, "Ø Verlust %": None, "Expected Value": None})
        else:
            sl_exits  = int((s[f"{pfx}Exit_Type"] == "SL").sum()) if sl_pct else 0
            wins      = s[s[f"{pfx}Success"] == 1][f"{pfx}Exit_Return"].dropna()
            losses    = s[s[f"{pfx}Success"] == 0][f"{pfx}Exit_Return"].dropna()
            eq        = s[f"{pfx}Success"].mean()
            avg_win   = wins.mean()   if len(wins)   > 0 else float("nan")
            avg_loss  = losses.mean() if len(losses) > 0 else float("nan")
            ev        = (eq * avg_win + (1 - eq) * avg_loss
                         if pd.notna(avg_win) and pd.notna(avg_loss) else float("nan"))
            rows.append({**base,
                "Setups":         len(s),
                "Erfolge":        int(s[f"{pfx}Success"].sum()),
                "Invalidiert":    int(s[f"{pfx}Invalidated"].sum()),
                "SL-Exits":       sl_exits,
                "Erfolgsquote":   round(eq, 4),
                "Ø Haltedauer":   round(s[f"{pfx}Hold_Days"].mean(), 2),
                "Ø Gewinn %":     round(avg_win,  2) if pd.notna(avg_win)  else None,
                "Ø Verlust %":    round(avg_loss, 2) if pd.notna(avg_loss) else None,
                "Expected Value": round(ev, 2)        if pd.notna(ev)       else None,
            })
    return pd.DataFrame(rows).sort_values("Erfolgsquote", ascending=False, na_position="last")


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("⚙️ Parameter")

    st.subheader("📂 Datei & Cache")
    input_file    = st.text_input("Ticker-Excel (Spalte D)", value="xetra_aktien_yahoo_mapping.xlsx")
    cache_max_age = st.number_input("Cache-Alter (Tage)", min_value=1, max_value=30, value=7)

    st.subheader("📊 MFI")
    mfi_windows = st.multiselect("MFI-Fenster (Tage)", options=[7, 10, 12, 14, 21, 28], default=[7],
        help="Kürzeres Fenster = sensitiver, längeres = geglätteter")
    mfi_thresholds = st.multiselect("MFI-Schwelle (Signal unter ...)",
        options=[5, 10, 15, 20, 25], default=[5])

    st.subheader("📦 Volumen")
    vol_options = st.multiselect("Volumen > X × 20-Tage-Ø",
        options=[1.0, 1.5, 2.0, 2.5, 3.0], default=[1.5])

    st.subheader("📉 RSI-Filter")
    usersii = st.checkbox("RSI-Filter aktivieren", value=True,
        help="MFI und RSI müssen gleichzeitig übersold sein")
    rsi_thresholds = []
    if usersii:
        rsi_thresholds = st.multiselect("RSI(14) unter ...",
            options=[25, 30, 35, 40], default=[30])

    st.subheader("🕯️ Kerzenmuster (Hammer)")
    use_hammer = st.checkbox("Hammer-Filter aktivieren", value=True,
        help="Unterer Docht muss mindestens X% der Kerzenrange ausmachen")
    hammer_thresholds = []
    if use_hammer:
        hammer_thresholds = st.multiselect("Mindest-Docht-Ratio",
            options=[0.5, 0.6, 0.7], default=[0.6],
            format_func=lambda x: f"{int(x*100)}%")

    st.subheader("📉 52-Wochen-Tief-Abstand")
    use_w52 = st.checkbox("52w-Filter aktivieren", value=True,
        help="Kurs muss mindestens X% über dem 52-Wochen-Tief liegen")
    w52_thresholds = []
    if use_w52:
        w52_thresholds = st.multiselect("Mindestabstand vom 52w-Tief",
            options=[5, 10, 15, 20], default=[15],
            format_func=lambda x: f">{x}%")

    st.subheader("🎯 Exit-Logik")
    use_low   = st.checkbox("Breakout Streng  (Low > Setup-High)",   value=False)
    use_close = st.checkbox("Breakout Moderat (Close > Setup-High)", value=True)

    use_sl = st.checkbox("Stop-Loss aktivieren", value=True,
        help="Misserfolg wenn Kurs X% unter Entry-Open fällt")
    sl_pcts = []
    if use_sl:
        sl_pcts = st.multiselect("Stop-Loss unter Entry-Open",
            options=[3, 5, 7, 10], default=[10],
            format_func=lambda x: f"-{x}%")

    st.subheader("📏 MA-Abstand")
    use_ma_dist = st.checkbox("MA-Abstand-Filter aktivieren", value=True,
        help="Kurs muss mindestens X% unter dem gleitenden Durchschnitt liegen")
    ma_dist_pcts = []
    ma_dist_wins = [20]
    if use_ma_dist:
        ma_dist_pcts = st.multiselect("Kurs mind. X% unter MA",
            options=[5, 10, 15, 20], default=[15],
            format_func=lambda x: f">{x}%")
        ma_dist_wins = st.multiselect("MA-Fenster",
            options=[20, 50], default=[20],
            format_func=lambda x: f"MA{x}")

    st.subheader("📅 Haltezeit")
    max_hold_days = st.slider("Max. Haltedauer (Tage)", min_value=5, max_value=60, value=30)

    st.subheader("🔍 Ansicht")
    min_setups_detail = st.number_input("Min. Setups für Detail-Ansicht", min_value=1, value=100)

    # ── Erweiterte / selten genutzte Filter ──────────────────
    with st.expander("⚙️ Erweiterte Filter", expanded=False):
        st.caption("Diese Filter haben in Tests keinen oder negativen Effekt gezeigt – für Experimente verfügbar.")

        st.markdown("**Take-Profit**")
        use_tp = st.checkbox("Take-Profit aktivieren", value=False,
            help="Erfolg erst wenn Kurs X% über Setup-High steigt")
        tp_pcts = []
        if use_tp:
            tp_pcts = st.multiselect("Gewinnziel über Setup-High",
                options=[1, 2, 3, 5, 7], default=[3],
                format_func=lambda x: f"+{x}%")

        st.markdown("**Zeit-basierter Exit**")
        use_time_exit = st.checkbox("Zeit-Exit aktivieren", value=False,
            help="Position wird nach X Tagen zum Close geschlossen")
        time_exits = []
        if use_time_exit:
            time_exits = st.multiselect("Exit nach X Tagen",
                options=[2, 3, 5, 7, 10], default=[3, 5],
                format_func=lambda x: f"{x} Tage")

        st.markdown("**Trailing Stop-Loss**")
        use_trail = st.checkbox("Trailing Stop aktivieren", value=False,
            help="Stop zieht mit wenn Kurs steigt")
        trail_pcts = []
        if use_trail:
            trail_pcts = st.multiselect("Trailing Stop (%)",
                options=[3, 5, 7, 10], default=[5, 7],
                format_func=lambda x: f"-{x}% vom Hoch")

        st.markdown("**ATR-Filter (Volatilität)**")
        use_atr = st.checkbox("ATR-Filter aktivieren", value=False,
            help="Filtert sehr volatile Aktien heraus")
        atr_maxes = []
        if use_atr:
            atr_maxes = st.multiselect("Max. ATR14 in % des Kurses",
                options=[2, 3, 4, 5, 7], default=[3, 5],
                format_func=lambda x: f"<{x}%")

        st.markdown("**SMA-Filter**")
        use_sma_filter = st.checkbox("SMA-Filter als Sweep testen", value=False)
        sma_window = st.slider("SMA-Fenster (Tage)", min_value=50, max_value=200, value=200, step=50)

        st.markdown("**Marktbreite-Filter**")
        use_breadth = st.checkbox("Marktbreite-Filter aktivieren", value=False,
            help="Signal nur wenn X% aller Aktien über MA20 liegen")
        breadth_mins = []
        if use_breadth:
            breadth_mins = st.multiselect("Mindest-Marktbreite",
                options=[40, 50, 60], default=[50],
                format_func=lambda x: f">{x}% über MA20")

        st.markdown("**60-Tage-Trendfilter**")
        use_trend60 = st.checkbox("60-Tage-Trendfilter aktivieren", value=False,
            help="Signal nur wenn Aktie in den letzten 60 Tagen gestiegen ist")

        st.markdown("**Relative Stärke vs. DAX**")
        usersi = st.checkbox("RS-Filter aktivieren", value=False,
            help="Aktie muss relativ stärker sein als der DAX")
        rs_mins = []
        if usersi:
            rs_mins = st.multiselect("Min. RS-Wert",
                options=[0.3, 0.5, 0.7, 1.0], default=[0.5],
                format_func=lambda x: f">{x}×")

        st.markdown("**Aufeinanderfolgende Verlust-Tage**")
        use_consec = st.checkbox("Verlust-Tage-Filter aktivieren", value=False)
        consec_downs = []
        if use_consec:
            consec_downs = st.multiselect("Mindestanzahl roter Tage",
                options=[2, 3, 4, 5], default=[3],
                format_func=lambda x: f"≥{x} Tage")

        st.markdown("**Abwärts-Gap**")
        use_gap = st.checkbox("Gap-Filter aktivieren", value=False,
            help="Open muss mindestens X% unter dem Vortages-Close liegen")
        gap_down_pcts = []
        if use_gap:
            gap_down_pcts = st.multiselect("Mindest-Gap nach unten",
                options=[1, 2, 3, 5], default=[2],
                format_func=lambda x: f">{x}%")

        st.markdown("**Bollinger Band**")
        use_bb = st.checkbox("Bollinger-Band-Filter aktivieren", value=False,
            help="Signal nur wenn Kurs unter dem unteren Bollinger Band liegt")
        bb_devs = []
        if use_bb:
            bb_devs = st.multiselect("Standardabweichungen (σ)",
                options=[1.5, 2.0, 2.5], default=[2.0],
                format_func=lambda x: f"{x}σ")

        st.markdown("**RSI-Divergenz**")
        use_div = st.checkbox("RSI-Divergenz aktivieren", value=False,
            help="Signal nur wenn Kurs fällt aber RSI steigt (nachlassender Verkaufsdruck)")
        div_windows = []
        if use_div:
            div_windows = st.multiselect("Vergleichsfenster (Tage zurück)",
                options=[3, 5, 7, 10], default=[5],
                format_func=lambda x: f"{x} Tage")

    breakout_modes_sel = []
    if use_low:   breakout_modes_sel.append(("low",   "streng"))
    if use_close: breakout_modes_sel.append(("close", "moderat"))

    # Preview-Count: Produkt aller aktiven Sweep-Dimensionen
    run_button = st.button("▶️ Berechnung starten", type="primary", width='stretch')

# ============================================================
# HAUPTBEREICH
# ============================================================
# Szenario-Vorschau im Hauptbereich (aktualisiert bei jeder Interaktion)
_n_breadth = (len(breadth_mins) + 1)    if use_breadth  else 1
_n_trend60 = 2                          if use_trend60  else 1
_preview_n = (
    max(len(vol_options), 1) *
    max(len(mfi_thresholds), 1) *
    max(len(mfi_windows), 1) *
    (max(len(rsi_thresholds), 1) if usersii else 1) *
    (2 if use_sma_filter else 1) *
    max(len(breakout_modes_sel), 1) *
    (max(len(hammer_thresholds), 1) if use_hammer else 1) *
    (max(len(w52_thresholds), 1)    if use_w52    else 1) *
    (max(len(sl_pcts), 1)           if use_sl     else 1) *
    (max(len(tp_pcts), 1)           if use_tp     else 1) *
    (max(len(consec_downs), 1)      if use_consec else 1) *
    (max(len(gap_down_pcts), 1)     if use_gap    else 1) *
    (max(len(ma_dist_pcts) * len(ma_dist_wins), 1) if use_ma_dist else 1) *
    (max(len(rs_mins), 1)           if usersi        else 1) *
    (max(len(time_exits), 1)        if use_time_exit else 1) *
    (max(len(atr_maxes), 1)         if use_atr       else 1) *
    (max(len(trail_pcts), 1)        if use_trail     else 1) *
    _n_breadth * _n_trend60 *
    (max(len(div_windows), 1) if use_div else 1) *
    (max(len(bb_devs), 1)     if use_bb  else 1)
)
st.sidebar.info(f"📐 **{_preview_n} Szenarien** werden berechnet")

# ── SIGNAL-SCANNER (immer verfügbar) ───────────────────────
with st.expander('📡 Heutige Signale – Kaufkandidaten für morgen', expanded=False):
    st.subheader("📡 Heutige Signale – Kaufkandidaten für morgen")
    st.caption(
        "Scannt alle Ticker nach Marktschluss und zeigt aktuelle Kaufkandidaten. "
        "Kein Backtest nötig – funktioniert unabhängig."
    )

    # ── Parameter direkt aus Sidebar (ohne Backtest) ──────────
    st.markdown("#### Scan-Parameter")
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        sig_mfi_w = st.selectbox("MFI-Fenster", [7, 10, 12, 14], index=0, key="sig_mfi_w")
        sig_mfi_t = st.selectbox("MFI-Schwelle", [5, 10, 15], index=0, key="sig_mfi_t")
        sig_vol_f = st.selectbox("Vol-Faktor", [1.5, 2.0, 2.5], index=0, key="sig_vol_f")
    with sc2:
        sig_rsi_t  = st.selectbox("RSI-Schwelle", [25, 30, 35, None],
                                   format_func=lambda x: f"RSI<{x}" if x else "kein RSI",
                                   index=1, key="sig_rsi_t")
        sig_hammer = st.selectbox("Hammer", [None, 0.5, 0.6, 0.7],
                                   format_func=lambda x: f">{int(x*100)}%" if x else "kein Hammer",
                                   index=2, key="sig_hammer")
    with sc3:
        sig_w52     = st.selectbox("52w-Abstand", [None, 5, 10, 15, 20],
                                    format_func=lambda x: f">{x}%" if x else "kein 52w-Filter",
                                    index=3, key="sig_w52")
        sig_ma_dist = st.selectbox("MA20-Abstand", [None, 5, 10, 15, 20],
                                    format_func=lambda x: f">{x}% unter MA20" if x else "kein MA-Filter",
                                    index=3, key="sig_ma_dist")
    with sc4:
        sig_sl = st.selectbox("Stop-Loss", [None, 3, 5, 7, 10],
                               format_func=lambda x: f"-{x}%" if x else "kein SL",
                               index=4, key="sig_sl")

    scan_button = st.button("🔍 Jetzt scannen", type="primary", width='stretch')

    if not scan_button:
        st.info("Parameter wählen und **Jetzt scannen** klicken – funktioniert auch ohne vorherigen Backtest.")
    else:
        # Ticker-Liste laden
        try:
            scan_tickers = (pd.read_excel(input_file).iloc[:, 3]
                            .dropna().astype(str).unique().tolist())
        except Exception as e:
            st.error(f"Ticker-Datei nicht gefunden: {e}")
            st.stop()

        sig_skip    = load_skip_list()
        sig_results = []
        sig_bar     = st.progress(0)
        sig_status  = st.empty()
        total_scan  = len(scan_tickers)

        for idx, ticker in enumerate(scan_tickers):
            sig_status.text(f"⏳ Scanne {ticker} ({idx+1}/{total_scan})")
            sig_bar.progress((idx + 1) / total_scan)

            if is_skipped(ticker, sig_skip, cache_max_age):
                continue
            try:
                # Frische Daten – immer direkt von Yahoo, kein Cache
                df_s = yf.Ticker(ticker).history(period="6mo")
                if df_s.empty or len(df_s) < 30:
                    continue
                df_s.index = df_s.index.tz_localize(None)

                # Letzter verfügbarer Handelstag (robust: egal ob Mo-Fr)
                last_date = df_s.index[-1].normalize()

                # Indikatoren
                df_s[f"MFI{sig_mfi_w}"] = ta.volume.money_flow_index(
                    df_s["High"], df_s["Low"], df_s["Close"], df_s["Volume"],
                    window=sig_mfi_w, fillna=False)
                if sig_rsi_t:
                    df_s["RSI"] = ta.momentum.rsi(df_s["Close"], window=14, fillna=False)
                df_s["Vol20"] = df_s["Volume"].rolling(20).mean()
                # MA20 immer berechnen für Anzeige im Ergebnis
                df_s["MA20"]    = df_s["Close"].rolling(20).mean()
                df_s["MADist20"] = (df_s["Close"] - df_s["MA20"]) / df_s["MA20"] * 100
                if sig_ma_dist:
                    pass  # Filter wird unten geprüft, Berechnung bereits oben

                # 52w-Tief aus längerem Cache
                low52 = None
                if sig_w52:
                    df_long = load_ticker(ticker, cache_max_age, sig_skip)
                    if df_long is not None and len(df_long) >= 50:
                        low52 = df_long["Low"].rolling(min(252, len(df_long))).min().iloc[-1]

                row_s = df_s.iloc[-1]

                # Filterbedingungen
                mfi_val = row_s[f"MFI{sig_mfi_w}"]
                mfi_ok  = pd.notna(mfi_val) and mfi_val < sig_mfi_t
                vol_ok  = pd.notna(row_s["Vol20"]) and row_s["Volume"] > sig_vol_f * row_s["Vol20"]

                if sig_rsi_t:
                    rsi_val = row_s.get("RSI", float("nan"))
                    rsi_ok  = pd.notna(rsi_val) and rsi_val < sig_rsi_t
                else:
                    rsi_ok = True

                if sig_hammer:
                    rng        = row_s["High"] - row_s["Low"]
                    hammer_ok  = (rng > 0 and
                                  (row_s["Close"] - row_s["Low"]) / rng >= sig_hammer)
                else:
                    hammer_ok = True

                if sig_w52 and low52 and not pd.isna(low52) and low52 > 0:
                    w52_ok = row_s["Close"] >= low52 * (1 + sig_w52 / 100)
                else:
                    w52_ok = (sig_w52 is None)

                # MA-Abstand
                if sig_ma_dist:
                    ma_dist_col = row_s.get("MADist20", float("nan"))
                    ma_dist_ok  = pd.notna(ma_dist_col) and ma_dist_col <= -sig_ma_dist
                else:
                    ma_dist_ok = True

                if not (mfi_ok and vol_ok and rsi_ok and hammer_ok and w52_ok and ma_dist_ok):
                    continue

                # Stop-Loss Level für Anzeige
                entry_est   = row_s["Close"]   # Schätzung: morgen Open ≈ heutiger Close
                sl_level_s  = round(entry_est * (1 - sig_sl / 100), 2) if sig_sl else None

                # MA20-Abstand berechnen für Anzeige
                ma20_dist_str = "–"
                if "MADist20" in df_s.columns:
                    ma20_val = row_s.get("MADist20", float("nan"))
                    if pd.notna(ma20_val):
                        ma20_dist_str = f"{ma20_val:.1f}%"

                entry = {
                    "Ticker":          ticker,
                    "Signal-Datum":    last_date.strftime("%d.%m.%Y"),
                    "Close":           round(row_s["Close"], 2),
                    "Setup-High":      round(row_s["High"], 2),
                    f"MFI{sig_mfi_w}": round(mfi_val, 1),
                    "Vol / Vol20":     round(row_s["Volume"] / row_s["Vol20"], 2),
                    "MA20-Abstand":    ma20_dist_str,
                    "Stop-Loss":       sl_level_s if sig_sl else "–",
                }
                if sig_rsi_t:
                    entry["RSI"] = round(row_s.get("RSI", float("nan")), 1)
                if sig_hammer:
                    rng = row_s["High"] - row_s["Low"]
                    entry["Docht %"] = round((row_s["Close"] - row_s["Low"]) / rng * 100, 1) if rng > 0 else "–"
                if sig_w52 and low52:
                    entry["Abst. 52w-Tief"] = f"{round((row_s['Close'] / low52 - 1) * 100, 1)}%"
                entry["⚡ Einstieg"] = "Morgen zum Open"

                sig_results.append(entry)

            except Exception:
                continue

        sig_bar.empty()
        sig_status.empty()

        if sig_results:
            sig_df = pd.DataFrame(sig_results)
            st.success(f"✅ **{len(sig_df)} Signal(e)** gefunden – letzter Handelstag: "
                       f"{sig_df['Signal-Datum'].iloc[0]}")
            st.dataframe(sig_df, width='stretch', hide_index=True)

            sig_buf = io.BytesIO()
            sig_df.to_excel(sig_buf, index=False, engine="openpyxl")
            sig_buf.seek(0)
            st.download_button(
                label="📥 Signale als Excel",
                data=sig_buf,
                file_name=f"{pd.Timestamp.today().strftime('%Y-%m-%d')}_MFI_Signale.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width='stretch'
            )
        else:
            st.warning(
                f"Keine Signale gefunden. "
                f"Letzter Handelstag in den Daten: "
                f"{last_date.strftime('%d.%m.%Y') if 'last_date' in dir() else 'unbekannt'}. "
                f"Hinweis: Am Wochenende ist der letzte Handelstag Freitag – "
                f"Signale von Freitag werden trotzdem korrekt angezeigt."
            )


# ── VIRTUELLES DEPOT (immer verfügbar) ──────────────────────
DEPOT_FILE    = Path("virtuelles_depot.csv")
HISTORIE_FILE = Path("depot_historie.csv")

def depot_laden() -> pd.DataFrame:
    if not DEPOT_FILE.exists():
        return pd.DataFrame(columns=[
            "Ticker", "Kaufdatum", "Kaufkurs", "Betrag", "Anteile",
            "Setup_High", "Stop_Loss", "Szenario"
        ])
    df = pd.read_csv(DEPOT_FILE, parse_dates=["Kaufdatum"])
    return df

def depot_speichern(df: pd.DataFrame):
    df.to_csv(DEPOT_FILE, index=False)

def historie_laden() -> pd.DataFrame:
    if not HISTORIE_FILE.exists():
        return pd.DataFrame(columns=[
            "Ticker", "Kaufdatum", "Verkaufdatum", "Kaufkurs", "Verkaufkurs",
            "Betrag", "Anteile", "GuV_EUR", "GuV_PCT", "Exit_Grund"
        ])
    return pd.read_csv(HISTORIE_FILE, parse_dates=["Kaufdatum", "Verkaufdatum"])

def historie_speichern(df: pd.DataFrame):
    df.to_csv(HISTORIE_FILE, index=False)

with st.expander("📂 Virtuelles Depot – Paper Trading", expanded=True):
    st.subheader("📂 Virtuelles Depot – Paper Trading")

    depot_df   = depot_laden()
    historie_df = historie_laden()

    # ── Aktuelle Kurse für offene Positionen laden ──────────
    if not depot_df.empty:
        st.markdown("#### 📊 Offene Positionen")
        aktuell   = {}
        hoch_seit = {}   # {ticker: (max_high, max_date)}
        with st.spinner("Lade aktuelle Kurse..."):
            for _, pos in depot_df.iterrows():
                ticker = pos["Ticker"]
                if ticker in aktuell:
                    continue
                try:
                    # Kurse ab Kaufdatum laden
                    kaufdatum = pd.Timestamp(pos["Kaufdatum"]).strftime("%Y-%m-%d")
                    hist = yf.Ticker(ticker).history(start=kaufdatum)
                    if hist.empty:
                        aktuell[ticker] = None
                        hoch_seit[ticker] = (None, None)
                        continue
                    hist.index = hist.index.tz_localize(None)
                    aktuell[ticker] = round(float(hist["Close"].iloc[-1]), 2)
                    # Höchstkurs seit Kauf
                    max_idx  = hist["High"].idxmax()
                    max_high = round(float(hist["High"].max()), 2)
                    max_date = pd.Timestamp(max_idx).strftime("%d.%m.%Y")
                    hoch_seit[ticker] = (max_high, max_date)
                except Exception:
                    aktuell[ticker] = None
                    hoch_seit[ticker] = (None, None)

        rows_display = []
        for _, pos in depot_df.iterrows():
            kurs = aktuell.get(pos["Ticker"])
            if kurs:
                guv_eur = round((kurs - pos["Kaufkurs"]) * pos["Anteile"], 2)
                guv_pct = round((kurs / pos["Kaufkurs"] - 1) * 100, 2)
                sl_hit  = kurs <= pos["Stop_Loss"]
            else:
                guv_eur = guv_pct = None
                sl_hit  = False

            # Höchstkurs seit Kauf
            hoch_info   = hoch_seit.get(pos["Ticker"], (None, None))
            hoch_kurs   = hoch_info[0]
            hoch_datum  = hoch_info[1]
            hoch_vs_kauf = (
                f"+{(hoch_kurs / pos['Kaufkurs'] - 1) * 100:.1f}%"
                if hoch_kurs and pos["Kaufkurs"] > 0 else "–"
            )

            rows_display.append({
                "Ticker":           pos["Ticker"],
                "Kaufdatum":        pos["Kaufdatum"].strftime("%d.%m.%Y") if pd.notna(pos["Kaufdatum"]) else "–",
                "Kaufkurs":         f"{pos['Kaufkurs']:.2f}€",
                "Akt. Kurs":        f"{kurs:.2f}€" if kurs else "–",
                "Betrag":           f"{pos['Betrag']:.0f}€",
                "Anteile":          f"{pos['Anteile']:.2f}",
                "Setup-High":       f"{pos['Setup_High']:.2f}€",
                "Stop-Loss":        f"{pos['Stop_Loss']:.2f}€",
                "G/V €":            f"{guv_eur:+.2f}€" if guv_eur is not None else "–",
                "G/V %":            f"{guv_pct:+.2f}%" if guv_pct is not None else "–",
                "⚠️ SL":            "🔴 HIT" if sl_hit else "✅",
                "Hoch seit Kauf":   f"{hoch_kurs:.2f}€" if hoch_kurs else "–",
                "Hoch am":          hoch_datum if hoch_datum else "–",
                "Hoch vs. Kauf":    hoch_vs_kauf,
                "Szenario":         pos["Szenario"],
            })

        disp_df = pd.DataFrame(rows_display)

        # Farbige Hervorhebung G/V
        def style_guv(val):
            if isinstance(val, str) and val.startswith("+"):
                return "color: green; font-weight: bold"
            elif isinstance(val, str) and val.startswith("-"):
                return "color: red; font-weight: bold"
            return ""

        st.dataframe(
            disp_df.style.applymap(style_guv, subset=["G/V €", "G/V %"]),
            width='stretch', hide_index=True
        )

        # Gesamtübersicht
        total_invest = depot_df["Betrag"].sum()
        guv_total    = sum(
            (aktuell.get(r["Ticker"], r["Kaufkurs"]) - r["Kaufkurs"]) * r["Anteile"]
            for _, r in depot_df.iterrows()
            if aktuell.get(r["Ticker"])
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Investiert",    f"{total_invest:.0f}€")
        c2.metric("Akt. G/V",      f"{guv_total:+.2f}€",
                  delta_color="normal")
        c3.metric("Akt. G/V %",    f"{guv_total/total_invest*100:+.2f}%" if total_invest > 0 else "–")

        # ── Kaufkurs nachträglich korrigieren ────────────────
        st.markdown("#### ✏️ Kaufkurs korrigieren")
        with st.form("kurs_korrektur"):
            kk1, kk2, kk3 = st.columns(3)
            with kk1:
                korr_ticker = st.selectbox("Ticker",
                                            depot_df["Ticker"].tolist(),
                                            key="korr_ticker")
            with kk2:
                # Aktuellen Kaufkurs als Default anzeigen
                aktueller_kk = float(depot_df[
                    depot_df["Ticker"] == depot_df["Ticker"].iloc[0]
                ]["Kaufkurs"].iloc[0]) if not depot_df.empty else 10.0
                korr_kurs = st.number_input("Neuer Kaufkurs (€)",
                                             min_value=0.01,
                                             value=aktueller_kk,
                                             step=0.01,
                                             key="korr_kurs")
            with kk3:
                korr_sl_pct = st.number_input("Stop-Loss neu berechnen (%)",
                                               min_value=1.0, max_value=30.0,
                                               value=10.0, step=0.5,
                                               key="korr_sl")
            korr_submit = st.form_submit_button("✏️ Kaufkurs aktualisieren")

            if korr_submit:
                mask = depot_df["Ticker"] == korr_ticker
                new_sl       = round(korr_kurs * (1 - korr_sl_pct / 100), 2)
                new_anteile  = round(
                    float(depot_df.loc[mask, "Betrag"].iloc[0]) / korr_kurs, 4)
                depot_df.loc[mask, "Kaufkurs"]  = korr_kurs
                depot_df.loc[mask, "Stop_Loss"] = new_sl
                depot_df.loc[mask, "Anteile"]   = new_anteile
                depot_speichern(depot_df)
                st.success(
                    f"✅ {korr_ticker} aktualisiert – "
                    f"Kaufkurs: {korr_kurs:.2f}€ | SL: {new_sl:.2f}€"
                )
                st.rerun()

        # ── Positionen schließen ──────────────────────────────
        st.markdown("#### 🔒 Position schließen")
        close_ticker = st.selectbox("Ticker auswählen",
                                    depot_df["Ticker"].tolist(),
                                    key="close_ticker")
        exit_grund   = st.selectbox("Exit-Grund",
                                    ["Breakout erreicht", "Stop-Loss", "Manuell", "Timeout"],
                                    key="exit_grund")
        close_btn    = st.button("Position schließen", key="close_btn")

        if close_btn:
            pos_row    = depot_df[depot_df["Ticker"] == close_ticker].iloc[0]
            vk_kurs    = aktuell.get(close_ticker, pos_row["Kaufkurs"])
            guv_e      = round((vk_kurs - pos_row["Kaufkurs"]) * pos_row["Anteile"], 2)
            guv_p      = round((vk_kurs / pos_row["Kaufkurs"] - 1) * 100, 2)

            # In Historie übertragen
            new_row = pd.DataFrame([{
                "Ticker":        close_ticker,
                "Kaufdatum":     pos_row["Kaufdatum"],
                "Verkaufdatum":  pd.Timestamp.today().normalize(),
                "Kaufkurs":      pos_row["Kaufkurs"],
                "Verkaufkurs":   vk_kurs,
                "Betrag":        pos_row["Betrag"],
                "Anteile":       pos_row["Anteile"],
                "GuV_EUR":       guv_e,
                "GuV_PCT":       guv_p,
                "Exit_Grund":    exit_grund,
            }])
            historie_df = pd.concat([historie_df, new_row], ignore_index=True)
            depot_df    = depot_df[depot_df["Ticker"] != close_ticker]
            depot_speichern(depot_df)
            historie_speichern(historie_df)
            st.success(f"✅ {close_ticker} geschlossen – G/V: {guv_e:+.2f}€ ({guv_p:+.2f}%)")
            st.rerun()

    else:
        st.info("Keine offenen Positionen. Signale über den Scanner einbuchen.")

    st.divider()

    # ── Neue Position manuell einbuchen ──────────────────────
    st.markdown("#### ➕ Position einbuchen")

    # Ticker vorab eingeben um Kurse zu laden (außerhalb des Forms)
    new_ticker_input = st.text_input("Ticker eingeben (für Kurs-Vorschau)",
                                      value="", placeholder="z.B. NP5.DE",
                                      key="new_ticker_preview")

    # Kurse laden wenn Ticker eingegeben
    signal_close   = None
    next_open      = None
    signal_high    = None

    if new_ticker_input.strip():
        try:
            prev_hist = yf.Ticker(new_ticker_input.strip()).history(period="5d")
            if not prev_hist.empty:
                prev_hist.index = prev_hist.index.tz_localize(None)
                # Signal-Tag = letzter verfügbarer Tag
                signal_close = round(float(prev_hist["Close"].iloc[-1]), 2)
                signal_high  = round(float(prev_hist["High"].iloc[-1]),  2)
                # Open Folgetag = nur wenn mindestens 2 Tage vorhanden
                if len(prev_hist) >= 2:
                    # Prüfe ob der letzte Tag bereits der "nächste" Tag ist
                    last_date   = prev_hist.index[-1].normalize()
                    second_last = prev_hist.index[-2].normalize()
                    today_norm  = pd.Timestamp.today().normalize()
                    # Wenn letzter Eintrag heute ist → kein Open Folgetag verfügbar
                    if last_date < today_norm:
                        next_open = round(float(prev_hist["Open"].iloc[-1]), 2)
                    else:
                        next_open = None

            # Info-Box mit geladenen Kursen
            info_cols = st.columns(3)
            info_cols[0].metric("Close Signal-Tag",
                                f"{signal_close:.2f}€" if signal_close else "–")
            info_cols[1].metric("Open Folgetag (Referenz)",
                                f"{next_open:.2f}€" if next_open else "noch nicht verfügbar")
            info_cols[2].metric("Setup-High (Signal-Tag)",
                                f"{signal_high:.2f}€" if signal_high else "–")
        except Exception:
            st.warning("Kurs konnte nicht geladen werden – bitte manuell eingeben.")

    with st.form("neue_position"):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            new_ticker    = st.text_input("Ticker", value=new_ticker_input,
                                           placeholder="z.B. NP5.DE")
            # Kaufkurs: vorausgefüllt mit Close, anpassbar (z.B. auf tatsächlichen Open)
            default_kurs  = signal_close if signal_close else 10.0
            new_kaufkurs  = st.number_input(
                "Kaufkurs (€) – anpassbar",
                min_value=0.01, value=default_kurs, step=0.01,
                help="Vorausgefüllt mit Close des Signal-Tags. "
                     "Bitte nach Kauf auf den tatsächlichen Open anpassen.")
        with fc2:
            new_betrag     = st.number_input("Investitionsbetrag (€)",
                                              min_value=1.0, value=1000.0, step=100.0)
            default_high   = signal_high if signal_high else (default_kurs * 1.01)
            new_setup_high = st.number_input("Setup-High (€)",
                                              min_value=0.01,
                                              value=round(default_high, 2),
                                              step=0.01)
        with fc3:
            new_sl_pct   = st.number_input("Stop-Loss (%)",
                                            min_value=1.0, max_value=30.0,
                                            value=10.0, step=0.5)
            new_szenario = st.text_input("Szenario", value="MFI-Signal")

        # Referenz-Info innerhalb des Forms
        if next_open:
            st.info(f"ℹ️ Open Folgetag war {next_open:.2f}€ – "
                    f"bitte Kaufkurs entsprechend anpassen falls abweichend.")

        submit = st.form_submit_button("📥 Einbuchen", width='stretch')

        if submit and new_ticker:
            new_sl_level = round(new_kaufkurs * (1 - new_sl_pct / 100), 2)
            new_anteile  = round(new_betrag / new_kaufkurs, 4)
            new_pos = pd.DataFrame([{
                "Ticker":       new_ticker.upper().strip(),
                "Kaufdatum":    pd.Timestamp.today().normalize(),
                "Kaufkurs":     new_kaufkurs,
                "Betrag":       new_betrag,
                "Anteile":      new_anteile,
                "Setup_High":   new_setup_high,
                "Stop_Loss":    new_sl_level,
                "Szenario":     new_szenario,
            }])
            depot_df = pd.concat([depot_df, new_pos], ignore_index=True)
            depot_speichern(depot_df)
            st.success(
                f"✅ {new_ticker.upper()} eingebucht – "
                f"{new_anteile:.2f} Anteile @ {new_kaufkurs:.2f}€ | "
                f"SL: {new_sl_level:.2f}€ | Setup-High: {new_setup_high:.2f}€"
            )
            st.rerun()

    # ── Handelshistorie ───────────────────────────────────────
    if not historie_df.empty:
        st.divider()
        st.markdown("#### 📋 Handelshistorie")
        hist_disp = historie_df.copy()
        hist_disp["Kaufdatum"]    = pd.to_datetime(hist_disp["Kaufdatum"]).dt.strftime("%d.%m.%Y")
        hist_disp["Verkaufdatum"] = pd.to_datetime(hist_disp["Verkaufdatum"]).dt.strftime("%d.%m.%Y")
        hist_disp["GuV_EUR"]      = hist_disp["GuV_EUR"].apply(lambda x: f"{x:+.2f}€")
        hist_disp["GuV_PCT"]      = hist_disp["GuV_PCT"].apply(lambda x: f"{x:+.2f}%")

        # Zusammenfassung
        total_guv  = historie_df["GuV_EUR"].sum()
        gewinner   = (historie_df["GuV_EUR"] > 0).sum()
        verlierer  = (historie_df["GuV_EUR"] <= 0).sum()
        win_rate   = gewinner / len(historie_df) * 100 if len(historie_df) > 0 else 0

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Abgeschlossene Trades", len(historie_df))
        s2.metric("Gewinner / Verlierer",  f"{gewinner} / {verlierer}")
        s3.metric("Trefferquote",          f"{win_rate:.1f}%")
        s4.metric("Gesamt G/V",            f"{total_guv:+.2f}€",
                  delta_color="normal")

        st.dataframe(hist_disp, width='stretch', hide_index=True)

if not run_button:
    st.info("👈 Parameter in der Sidebar anpassen und **Berechnung starten** klicken.")
    with st.expander("ℹ️ Parameter-Erklärungen"):
        st.markdown("""
| Parameter | Erklärung |
|---|---|
| **MFI-Fenster** | Berechnungszeitraum des Money Flow Index. 7 Tage = sehr sensitiv, 28 Tage = geglättet |
| **MFI-Schwelle** | Signal bei MFI unter diesem Wert – je niedriger, desto extremer die Übersold-Situation |
| **Vol-Faktor** | Volumen muss X-faches des 20-Tage-Durchschnitts sein |
| **RSI-Filter** | Zusätzliche Übersold-Bestätigung via RSI(14) |
| **Hammer** | Unterer Kerzendocht muss mind. X% der Tagesrange ausmachen – signalisiert intraday Kaufdruck |
| **52w-Abstand** | Kurs muss mind. X% über dem 52-Wochen-Tief liegen – filtert Aktien in freiem Fall |
| **Take-Profit** | Erfolg erst wenn Kurs X% über Setup-High steigt – filtert schwache Ausbrüche |
| **Stop-Loss** | Misserfolg wenn Kurs X% unter Entry-Open fällt – simuliert realistisches Risikomanagement |
| **SMA-Filter** | Nur Setups im Aufwärtstrend (Kurs über SMA) |
| **Max. Haltedauer** | Nach X Tagen ohne Exit wird Setup als Misserfolg gewertet |
        """)
    st.stop()

# Validierung
errors = []
if not mfi_thresholds:            errors.append("MFI-Schwelle fehlt")
if not mfi_windows:               errors.append("MFI-Fenster fehlt")
if not vol_options:               errors.append("Volumen-Faktor fehlt")
if not use_low and not use_close: errors.append("Kein Breakout-Modus gewählt")
if usersii and not rsi_thresholds: errors.append("RSI aktiv aber keine Schwelle gewählt")
if use_tp  and not tp_pcts:       errors.append("Take-Profit aktiv aber kein Ziel gewählt")
if use_sl  and not sl_pcts:       errors.append("Stop-Loss aktiv aber kein Level gewählt")
for e in errors: st.error(f"❌ {e}")
if errors: st.stop()

try:
    tickers = (pd.read_excel(input_file).iloc[:, 3]
               .dropna().astype(str).unique().tolist())
except FileNotFoundError:
    st.error(f"Datei nicht gefunden: `{input_file}`"); st.stop()

scenarios = build_scenarios(
    vol_options, mfi_thresholds, mfi_windows,
    rsi_thresholds if usersii else [],
    use_sma_filter, breakout_modes_sel,
    hammer_thresholds if use_hammer else [],
    w52_thresholds if use_w52 else [],
    sl_pcts if use_sl else [],
    tp_pcts if use_tp else [],
    consec_downs  if use_consec  else [],
    gap_down_pcts if use_gap     else [],
    ma_dist_pcts  if use_ma_dist else [],
    ma_dist_wins  if use_ma_dist else [20],
    rs_mins       if usersi      else [],
    time_exits    if use_time_exit else [],
    atr_maxes     if use_atr      else [],
    trail_pcts    if use_trail    else [],
    breadth_mins  if use_breadth  else [],
    use_trend60,
    sma_sweep_active=use_sma_filter,
)

skip_list_pre = load_skip_list()
cached_count  = sum(1 for t in tickers if is_cache_fresh(cache_path(t), cache_max_age))
skipped_count = sum(1 for t in tickers
                    if not is_cache_fresh(cache_path(t), cache_max_age)
                    and is_skipped(t, skip_list_pre, cache_max_age))
missing_count = len(tickers) - cached_count - skipped_count

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Ticker gesamt", len(tickers))
c2.metric("Im Cache",      cached_count)
c3.metric("Neu laden",     missing_count)
c4.metric("Übersprungen",  skipped_count)
c5.metric("Szenarien",     len(scenarios))

progress_bar = st.progress(0)
status_text  = st.empty()

# DAX für RS-Filter laden (einmal für alle Ticker)
dax_df = None
if any(s[16] for s in scenarios):
    try:
        dax_raw = yf.Ticker("^GDAXI").history(period="3y")
        if not dax_raw.empty:
            dax_df = dax_raw.copy()
            dax_df.index = dax_df.index.tz_localize(None)
    except Exception:
        st.warning("⚠️ DAX-Daten konnten nicht geladen werden – RS-Filter deaktiviert.")

# Marktbreite vorberechnen: Anteil Aktien über MA20 pro Handelstag
breadth_df = None
if any(s[20] for s in scenarios):
    with st.spinner("📊 Berechne Marktbreite..."):
        try:
            skip_tmp = load_skip_list()
            ma20_above = {}  # {date: count_above}
            ma20_total = {}  # {date: count_total}
            for t in tickers:
                if is_skipped(t, skip_tmp, cache_max_age):
                    continue
                df_tmp = load_ticker(t, cache_max_age, skip_tmp)
                if df_tmp is None:
                    continue
                ma20_tmp = df_tmp["Close"].rolling(20).mean()
                above    = (df_tmp["Close"] > ma20_tmp)
                for dt, val in above.items():
                    dt_norm = pd.Timestamp(dt).normalize()
                    if pd.notna(val):
                        ma20_above[dt_norm] = ma20_above.get(dt_norm, 0) + int(val)
                        ma20_total[dt_norm] = ma20_total.get(dt_norm, 0) + 1
            breadth_df = {
                dt: (ma20_above[dt] / ma20_total[dt] * 100)
                for dt in ma20_above if ma20_total.get(dt, 0) > 0
            }
        except Exception as e:
            st.warning(f"⚠️ Marktbreite konnte nicht berechnet werden: {e}")

all_data = run_backtest(tickers, scenarios, max_hold_days, sma_window,
                        cache_max_age, progress_bar, status_text,
                        dax_df=dax_df, breadth_df=breadth_df)
progress_bar.empty(); status_text.empty()

if all_data.empty:
    st.error("Keine Daten geladen."); st.stop()

summary_df = build_summary(all_data, scenarios)
st.session_state["summary_df"] = summary_df
st.session_state["all_data"]   = all_data
st.session_state["scenarios"]  = scenarios
st.success(f"✅ Fertig – {len(summary_df)} Szenarien | {summary_df['Setups'].sum():,} Setups gesamt")



# ============================================================
# TABS – aus session_state laden damit sie nach Download erhalten bleiben
# ============================================================
if "summary_df" in st.session_state:
    summary_df = st.session_state["summary_df"]
    all_data   = st.session_state["all_data"]
    scenarios  = st.session_state["scenarios"]

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["🏆 Ranking", "🗺️ Heatmaps", "🔍 Detail-Setups", "💰 Rendite-Analyse",
     "📅 Saisonalität", "💾 Export"])

if "summary_df" not in st.session_state:
    for tab in [tab1, tab2, tab3, tab4, tab5, tab6]:
        with tab:
            st.info("👈 Berechnung starten um Ergebnisse anzuzeigen.")
    st.stop()

# ── TAB 1: RANKING ──────────────────────────────────────────
with tab1:
    st.subheader("Alle Szenarien – sortiert nach Erfolgsquote")
    min_s = st.slider("Mindest-Setups anzeigen", 0, 1000, 0, key="rank_filter")
    disp  = summary_df[summary_df["Setups"] >= min_s].copy()
    disp["Erfolgsquote"] = disp["Erfolgsquote"].apply(
        lambda x: f"{x*100:.2f}%" if pd.notna(x) else "–")
    st.dataframe(disp, width='stretch', hide_index=True)
    st.caption(f"{len(disp)} von {len(summary_df)} Szenarien")

# ── TAB 2: HEATMAPS ─────────────────────────────────────────
with tab2:
    st.subheader("Erfolgsquote als Heatmap")
    hm_bmode = "close" if st.radio("Breakout", ["moderat (close)", "streng (low)"],
                                    horizontal=True) == "moderat (close)" else "low"
    hm_mfi_w = (st.select_slider("MFI-Fenster", options=sorted(mfi_windows))
                if len(mfi_windows) > 1 else mfi_windows[0])
    hm_sma_f = (st.radio("SMA-Filter", ["ohne", "mit"], horizontal=True) == "mit") \
               if use_sma_filter else False
    hm_rsi   = (st.selectbox("RSI-Filter", ["–"] + [str(r) for r in rsi_thresholds])
                if usersii and rsi_thresholds else "–")

    sub = summary_df[
        (summary_df["Breakout"]   == hm_bmode) &
        (summary_df["MFI-Fenster"]== hm_mfi_w) &
        (summary_df["SMA-Filter"] == ("✓" if hm_sma_f else "–"))
    ]
    if usersii and hm_rsi != "–":
        sub = sub[sub["RSI-Filter"] == int(hm_rsi)]

    if sub.empty or sub["Erfolgsquote"].isna().all():
        st.info("Keine Daten für diese Auswahl.")
    else:
        pivot_e = sub.pivot_table(index="Vol-Faktor", columns="MFI-Schwelle",
                                   values="Erfolgsquote", aggfunc="mean")
        pivot_s = sub.pivot_table(index="Vol-Faktor", columns="MFI-Schwelle",
                                   values="Setups", aggfunc="sum")
        fig = go.Figure(go.Heatmap(
            z=(pivot_e.values * 100).round(2),
            x=[f"MFI<{c}" for c in pivot_e.columns],
            y=[f"Vol>{r}×" for r in pivot_e.index],
            colorscale="RdYlGn",
            text=(pivot_e.values * 100).round(2),
            texttemplate="%{text:.2f}%",
            colorbar=dict(title="Erfolgsquote %")
        ))
        fig.update_layout(xaxis_title="MFI-Schwelle", yaxis_title="Vol-Faktor",
                          height=400, margin=dict(l=60, r=20, t=30, b=40))
        st.plotly_chart(fig, width='stretch')
        st.caption("Anzahl Setups")
        st.dataframe(pivot_s, width='stretch')

# ── TAB 3: DETAIL-SETUPS ────────────────────────────────────
with tab3:
    st.subheader("Detail-Setups")
    eligible = summary_df[
        (summary_df["Setups"] >= min_setups_detail) &
        summary_df["Erfolgsquote"].notna()
    ].head(20)

    if eligible.empty:
        st.info(f"Keine Szenarien mit ≥ {min_setups_detail} Setups.")
    else:
        selected = st.selectbox("Szenario auswählen", eligible["Szenario"].tolist())
        pfx = next(pfx for n, pfx, *_ in scenarios if n == selected)

        base_cols = ["Ticker", "Open", "High", "Low", "Close", "Volume", "Vol20"]
        ind_cols  = [c for c in all_data.columns
                     if c.startswith("MFI") or c.startswith("RSI")
                     or c in ("SMA", "Low52w", "CandleRange")]
        extra     = [f"{pfx}Setup", f"{pfx}Success", f"{pfx}Invalidated",
                     f"{pfx}Hold_Days", f"{pfx}Entry_Open", f"{pfx}Exit_Type"]
        cols      = [c for c in base_cols + ind_cols + extra if c in all_data.columns]
        detail_df = all_data[all_data[f"{pfx}Setup"] == 1][cols].copy()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Setups",       len(detail_df))
        c2.metric("Erfolge",      int(detail_df[f"{pfx}Success"].sum()))
        c3.metric("Erfolgsquote", f"{detail_df[f'{pfx}Success'].mean()*100:.2f}%")
        c4.metric("Ø Haltedauer", f"{detail_df[f'{pfx}Hold_Days'].mean():.1f} Tage")

        # Exit-Typen Übersicht
        if f"{pfx}Exit_Type" in detail_df.columns:
            exit_counts = detail_df[f"{pfx}Exit_Type"].value_counts()
            st.caption("Exit-Typen: " + " | ".join(f"{k}: {v}" for k, v in exit_counts.items()))

        filt = st.radio("Anzeigen", ["Alle", "Nur Erfolge", "Nur Misserfolge"],
                         horizontal=True, key="det_filter")
        if filt == "Nur Erfolge":
            detail_df = detail_df[detail_df[f"{pfx}Success"] == 1]
        elif filt == "Nur Misserfolge":
            detail_df = detail_df[detail_df[f"{pfx}Success"] == 0]
        st.dataframe(detail_df, width='stretch')


# ── TAB 4: RENDITE-ANALYSE ──────────────────────────────────
with tab4:
    st.subheader("Rendite-Analyse – Gewinn vs. Verlust")

    # Ranking nach Expected Value
    ev_df = summary_df[
        (summary_df["Setups"] >= min_setups_detail) &
        summary_df["Expected Value"].notna()
    ].copy()

    if ev_df.empty:
        st.info("Keine Daten verfügbar. Bitte Berechnung mit min. Setups > 0 starten.")
    else:
        st.markdown("#### Ranking nach Expected Value")
        disp_ev = ev_df[["Szenario", "Setups", "Erfolgsquote",
                          "Ø Gewinn %", "Ø Verlust %", "Expected Value",
                          "Ø Haltedauer"]].copy()
        disp_ev["Erfolgsquote"] = disp_ev["Erfolgsquote"].apply(
            lambda x: f"{x*100:.1f}%" if pd.notna(x) else "–")
        disp_ev = disp_ev.sort_values("Expected Value", ascending=False)
        st.dataframe(disp_ev, width='stretch', hide_index=True)
        st.caption("Expected Value = Erfolgsquote × Ø Gewinn + (1 - Erfolgsquote) × Ø Verlust")

        st.divider()
        st.markdown("#### Detail: Renditeverteilung für ein Szenario")

        sel_ev = st.selectbox("Szenario auswählen",
                               ev_df.sort_values("Expected Value", ascending=False)["Szenario"].tolist(),
                               key="ev_sel")
        pfx_ev = next(pfx for n, pfx, *_ in scenarios if n == sel_ev)

        setup_ev = all_data[all_data[f"{pfx_ev}Setup"] == 1].copy()
        ret_col  = f"{pfx_ev}Exit_Return"
        suc_col  = f"{pfx_ev}Success"

        if ret_col not in setup_ev.columns:
            st.info("Keine Rendite-Daten für dieses Szenario.")
        else:
            wins_r   = setup_ev[setup_ev[suc_col] == 1][ret_col].dropna()
            losses_r = setup_ev[setup_ev[suc_col] == 0][ret_col].dropna()

            m1, m2, m3, m4, m5 = st.columns(5)
            eq_val = setup_ev[suc_col].mean()
            aw = wins_r.mean()   if len(wins_r)   > 0 else float("nan")
            al = losses_r.mean() if len(losses_r) > 0 else float("nan")
            ev_val = eq_val * aw + (1 - eq_val) * al if pd.notna(aw) and pd.notna(al) else float("nan")

            m1.metric("Erfolgsquote",   f"{eq_val*100:.1f}%")
            m2.metric("Ø Gewinn",       f"{aw:.2f}%" if pd.notna(aw) else "–")
            m3.metric("Ø Verlust",      f"{al:.2f}%" if pd.notna(al) else "–")
            m4.metric("Expected Value", f"{ev_val:.2f}%" if pd.notna(ev_val) else "–",
                      help="Erwartete Rendite pro Trade")
            m5.metric("Chance/Risiko",  f"{abs(aw/al):.2f}x" if pd.notna(aw) and pd.notna(al) and al != 0 else "–",
                      help="Verhältnis Ø Gewinn zu Ø Verlust (>1 = Gewinn größer als Verlust)")

            # Histogramm Renditeverteilung
            fig_hist = go.Figure()
            if len(wins_r) > 0:
                fig_hist.add_trace(go.Histogram(
                    x=wins_r, name="Erfolge", marker_color="rgba(50,200,100,0.7)",
                    xbins=dict(size=0.5), opacity=0.8))
            if len(losses_r) > 0:
                fig_hist.add_trace(go.Histogram(
                    x=losses_r, name="Misserfolge", marker_color="rgba(220,50,50,0.7)",
                    xbins=dict(size=0.5), opacity=0.8))
            fig_hist.add_vline(x=0, line_dash="dash", line_color="white", opacity=0.5)
            if pd.notna(ev_val):
                fig_hist.add_vline(x=ev_val, line_dash="dot", line_color="yellow",
                                   annotation_text=f"EV: {ev_val:.2f}%",
                                   annotation_position="top right")
            fig_hist.update_layout(
                barmode="overlay",
                xaxis_title="Rendite % (vs. Entry-Open)",
                yaxis_title="Anzahl Setups",
                height=400,
                legend=dict(orientation="h", y=1.05),
                margin=dict(l=40, r=20, t=40, b=40)
            )
            st.plotly_chart(fig_hist, width='stretch')

            # Rendite nach Exit-Typ
            if f"{pfx_ev}Exit_Type" in setup_ev.columns:
                st.markdown("**Ø Rendite nach Exit-Typ**")
                exit_stats = (setup_ev.groupby(f"{pfx_ev}Exit_Type")[ret_col]
                              .agg(["mean", "count"])
                              .rename(columns={"mean": "Ø Rendite %", "count": "Anzahl"}))
                exit_stats["Ø Rendite %"] = exit_stats["Ø Rendite %"].round(2)
                st.dataframe(exit_stats, width='stretch')


# ── TAB 5: SAISONALITÄT ─────────────────────────────────────
with tab5:
    st.subheader("Saisonalität – Erfolgsquote nach Zeitraum")

    eligible_s = summary_df[
        (summary_df["Setups"] >= min_setups_detail) &
        summary_df["Erfolgsquote"].notna()
    ].head(10)

    if eligible_s.empty:
        st.info("Keine Szenarien mit ausreichend Setups.")
    else:
        sel_s = st.selectbox("Szenario", eligible_s["Szenario"].tolist(), key="seas_sel")
        pfx_s = next(pfx for n, pfx, *_ in scenarios if n == sel_s)

        setup_rows = all_data[all_data[f"{pfx_s}Setup"] == 1].copy()
        datum = pd.to_datetime(setup_rows["Datum"], errors="coerce")
        datum = datum[datum.dt.year >= 2000]
        setup_rows = setup_rows.loc[datum.index]
        setup_rows["Monat"]   = datum.dt.month
        setup_rows["Quartal"] = datum.dt.quarter
        setup_rows["Jahr"]    = datum.dt.year

        col_s1, col_s2 = st.columns(2)

        with col_s1:
            st.markdown("**Nach Monat**")
            mon = (setup_rows.groupby("Monat")[f"{pfx_s}Success"]
                   .agg(["mean", "count"]).rename(columns={"mean": "Erfolgsquote", "count": "Setups"}))
            mon["Monat"] = ["Jan","Feb","Mär","Apr","Mai","Jun",
                            "Jul","Aug","Sep","Okt","Nov","Dez"][:len(mon)]
            mon = mon.set_index("Monat")
            fig_m = go.Figure(go.Bar(
                x=mon.index, y=(mon["Erfolgsquote"] * 100).round(2),
                text=(mon["Erfolgsquote"] * 100).round(1),
                texttemplate="%{text}%",
                marker_color=(mon["Erfolgsquote"] * 100).apply(
                    lambda v: f"rgb({max(0,int(255-v*5))},{min(255,int(v*5))},80)")
            ))
            fig_m.update_layout(yaxis_title="Erfolgsquote %", height=350,
                                margin=dict(l=40, r=10, t=20, b=40))
            st.plotly_chart(fig_m, width='stretch')
            st.dataframe(mon[["Setups", "Erfolgsquote"]].assign(
                Erfolgsquote=lambda d: d["Erfolgsquote"].apply(lambda x: f"{x*100:.1f}%")),
                width='stretch')

        with col_s2:
            st.markdown("**Nach Jahr**")
            yr = (setup_rows.groupby("Jahr")[f"{pfx_s}Success"]
                  .agg(["mean", "count"]).rename(columns={"mean": "Erfolgsquote", "count": "Setups"}))
            fig_y = go.Figure(go.Bar(
                x=yr.index.astype(str), y=(yr["Erfolgsquote"] * 100).round(2),
                text=(yr["Erfolgsquote"] * 100).round(1),
                texttemplate="%{text}%",
                marker_color=(yr["Erfolgsquote"] * 100).apply(
                    lambda v: f"rgb({max(0,int(255-v*5))},{min(255,int(v*5))},80)")
            ))
            fig_y.update_layout(yaxis_title="Erfolgsquote %", height=350,
                                margin=dict(l=40, r=10, t=20, b=40))
            st.plotly_chart(fig_y, width='stretch')
            st.dataframe(yr[["Setups", "Erfolgsquote"]].assign(
                Erfolgsquote=lambda d: d["Erfolgsquote"].apply(lambda x: f"{x*100:.1f}%")),
                width='stretch')

# ── TAB 6: EXPORT ───────────────────────────────────────────
with tab6:
    st.subheader("Excel-Export")
    buffer = io.BytesIO()
    base_cols = ["Ticker", "Open", "High", "Low", "Close", "Volume", "Vol20"]

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Ranking", index=False)
        top_n = summary_df[summary_df["Setups"] >= min_setups_detail].head(10)
        for _, row in top_n.iterrows():
            pfx  = next(pfx for n, pfx, *_ in scenarios if n == row["Szenario"])
            sname = f"Top_{row['Szenario'][:27]}"
            ind_c = [c for c in all_data.columns
                     if c.startswith("MFI") or c.startswith("RSI")
                     or c in ("SMA", "Low52w", "CandleRange")]
            extra = [f"{pfx}Setup", f"{pfx}Success", f"{pfx}Invalidated",
                     f"{pfx}Hold_Days", f"{pfx}Entry_Open", f"{pfx}Exit_Type"]
            cols  = [c for c in base_cols + ind_c + extra if c in all_data.columns]
            all_data[all_data[f"{pfx}Setup"] == 1][cols].to_excel(
                writer, sheet_name=sname, index=True)

    buffer.seek(0)
    st.download_button(
        label="📥 Excel herunterladen", data=buffer,
        file_name=f"{datetime.today().strftime('%Y-%m-%d')}_MFI_Backtest.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width='stretch')
    st.caption(f"Enthält: Ranking + Top-{min(10, len(top_n))} Detail-Sheets")
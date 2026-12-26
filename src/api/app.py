from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from src.data.fetch_data import fetch_crypto_ohlcv, fetch_gold_yfinance, load_ohlcv_csv, resample_ohlcv
from src.features.indicators import add_indicators
from src.models.train import predict_bundle_signals
from src.strategy.risk import build_trade_plan
from src.strategy.signal import generate_signal
from src.utils.alerts import send_telegram_message, send_trade_alert
from src.utils.config import load_config

app = FastAPI(title="XAU/USD AI Candle Predictor", version="1.2.0")

SUPPORTED_MARKETS = {
    "GC=F": {"label": "XAU/USD (Gold)", "source": "yfinance"},
}


def _load_model_bundle(models_dir: Path, model_name: str = "savittrading") -> dict[str, Any]:
    model_path = models_dir / f"{model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run: .venv/bin/python -m src.models.train"
        )
    return joblib.load(model_path)


def _get_latest_candles(
    cfg: dict, symbol: str, refresh: bool = True
) -> tuple[pd.DataFrame, str]:
    market_cfg = cfg["market"]
    raw_dir = Path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    timeframe = market_cfg["timeframe"]
    source = SUPPORTED_MARKETS.get(symbol, {}).get("source", market_cfg.get("source", "yfinance"))

    if refresh:
        try:
            if source == "ccxt":
                csv_path = fetch_crypto_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    limit=300,
                    exchange_id=market_cfg.get("exchange", "binance"),
                    output_dir=raw_dir,
                )
                return load_ohlcv_csv(csv_path), "live (binance 24/7)"
            csv_path = fetch_gold_yfinance(
                symbol=symbol,
                timeframe=timeframe,
                period="30d" if timeframe == "15m" else "5d",
                output_dir=raw_dir,
            )
            return resample_ohlcv(load_ohlcv_csv(csv_path), timeframe), "live (yfinance)"
        except Exception:
            pass

    safe_symbol = symbol.replace("=", "_").replace("/", "_")
    tf_matching = sorted(raw_dir.glob(f"*{safe_symbol}*{timeframe}.csv"))
    matching = tf_matching or sorted(raw_dir.glob(f"*{safe_symbol}*.csv"))
    if matching:
        return resample_ohlcv(load_ohlcv_csv(matching[0]), timeframe), f"cached ({matching[0].name})"

    configured = cfg.get("paths", {}).get("train_dataset")
    if configured and Path(configured).exists():
        p = Path(configured)
        return resample_ohlcv(load_ohlcv_csv(p), timeframe), f"cached ({p.name})"

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV data found in {raw_dir}. Run scripts/download_dataset.py first."
        )
    return resample_ohlcv(load_ohlcv_csv(csv_files[0]), timeframe), f"cached ({csv_files[0].name})"


@app.get("/api/predict")
def predict_latest(
    symbol: str = Query(default="GC=F"),
    balance: float = Query(default=1000.0, gt=0),
    risk_pct: float = Query(default=0.5, gt=0, le=10.0),
    threshold_pct: float = Query(default=48.0, ge=20.0, le=95.0),
    refresh: bool = Query(default=True),
) -> dict[str, Any]:
    """Fetch latest 5m candles, run ML model across chart history, and return SL/TP plan."""
    cfg = load_config()
    feat_cfg = cfg["features"]
    risk_cfg = dict(cfg["risk"])
    risk_cfg["account_balance"] = balance
    risk_cfg["risk_per_trade_pct"] = risk_pct / 100.0
    threshold = threshold_pct / 100.0

    try:
        model_name = cfg["paths"].get("model_name", "savittrading")
        bundle = _load_model_bundle(Path(cfg["paths"]["models_dir"]), model_name=model_name)
        raw_df, data_source = _get_latest_candles(cfg, symbol=symbol, refresh=refresh)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    df = add_indicators(
        raw_df,
        ema_fast=feat_cfg["ema_fast"],
        ema_slow=feat_cfg["ema_slow"],
        rsi_period=feat_cfg["rsi_period"],
        atr_period=feat_cfg["atr_period"],
    )

    feature_cols = bundle["feature_cols"]
    valid_df = df.dropna(subset=feature_cols).reset_index(drop=True)
    if valid_df.empty:
        raise HTTPException(status_code=500, detail="Not enough candles to compute indicators.")

    chart_df = valid_df.tail(180).reset_index(drop=True)
    session_cfg = bundle.get("session") or cfg.get("session")
    all_signals, p_buy_arr, p_sell_arr, p_hold_arr = predict_bundle_signals(
        bundle, chart_df, threshold=threshold, session_cfg=session_cfg
    )
    label_map = {1: "BUY", -1: "SELL", 0: "HOLD"}

    candles = []
    ema_fast_pts = []
    ema_slow_pts = []
    markers = []

    for idx, row in chart_df.iterrows():
        t = int(pd.to_datetime(row["timestamp"], utc=True).timestamp())
        candles.append(
            {
                "time": t,
                "open": round(float(row["open"]), 2),
                "high": round(float(row["high"]), 2),
                "low": round(float(row["low"]), 2),
                "close": round(float(row["close"]), 2),
            }
        )
        ema_fast_pts.append({"time": t, "value": round(float(row["ema_fast"]), 2)})
        ema_slow_pts.append({"time": t, "value": round(float(row["ema_slow"]), 2)})

        sig_cls = int(all_signals[idx])
        if sig_cls == 1:
            markers.append(
                {
                    "time": t,
                    "position": "belowBar",
                    "color": "#10b981",
                    "shape": "arrowUp",
                    "text": f"BUY {float(p_buy_arr[idx]) * 100:.0f}%",
                }
            )
        elif sig_cls == -1:
            markers.append(
                {
                    "time": t,
                    "position": "aboveBar",
                    "color": "#ef4444",
                    "shape": "arrowDown",
                    "text": f"SELL {float(p_sell_arr[idx]) * 100:.0f}%",
                }
            )

    latest_row = chart_df.iloc[-1]
    latest_sig = int(all_signals[-1])
    latest_buy = float(p_buy_arr[-1])
    latest_sell = float(p_sell_arr[-1])
    latest_hold = float(p_hold_arr[-1])

    prob_dict = {
        "BUY": round(latest_buy * 100, 1),
        "SELL": round(latest_sell * 100, 1),
        "HOLD": round(latest_hold * 100, 1),
    }

    if latest_sig == 1:
        pred_class, pred_prob = 1, latest_buy
    elif latest_sig == -1:
        pred_class, pred_prob = -1, latest_sell
    else:
        pred_class = 0
        pred_prob = max(latest_buy, latest_sell)

    signal = generate_signal(
        latest_row=latest_row,
        predicted_class=pred_class,
        class_probability=pred_prob,
        threshold=threshold,
        risk_cfg=risk_cfg,
    )

    # Always provide exact SL/TP levels (using the higher-probability direction between BUY and SELL)
    buy_p = prob_dict.get("BUY", 0.0)
    sell_p = prob_dict.get("SELL", 0.0)
    lean_side = "SELL" if (pred_class == -1 or (pred_class == 0 and sell_p > buy_p)) else "BUY"
    ref_plan = build_trade_plan(
        side=lean_side,
        entry=float(latest_row["close"]),
        atr=float(latest_row["atr"]),
        account_balance=risk_cfg["account_balance"],
        risk_per_trade_pct=risk_cfg["risk_per_trade_pct"],
        atr_sl_multiplier=risk_cfg["atr_sl_multiplier"],
        min_risk_reward=risk_cfg["min_risk_reward"],
    )

    entry = round(signal["entry"] if signal else ref_plan.entry, 2)
    stop_loss = round(signal["stop_loss"] if signal else ref_plan.stop_loss, 2)
    take_profit = round(signal["take_profit"] if signal else ref_plan.take_profit, 2)
    risk_amount = round(signal["risk_amount"] if signal else ref_plan.risk_amount, 2)
    rr_ratio = float(risk_cfg["min_risk_reward"])
    potential_profit = round(risk_amount * rr_ratio, 2)

    prev_close = float(chart_df.iloc[-2]["close"]) if len(chart_df) > 1 else float(latest_row["close"])
    change_pct = ((float(latest_row["close"]) - prev_close) / prev_close) * 100 if prev_close else 0.0
    last_ts = pd.to_datetime(latest_row["timestamp"], utc=True).strftime("%Y-%m-%d %H:%M UTC")

    alert_status = "skipped"
    if refresh and signal is not None:
        _, alert_status = send_trade_alert(
            signal=signal,
            timeframe=cfg["market"]["timeframe"],
            candle_time=last_ts,
            symbol_label="XAU/USD",
            deduplicate=True,
        )

    return {
        "model_name": bundle.get("model_name", "savittrading"),
        "symbol": symbol,
        "label": SUPPORTED_MARKETS.get(symbol, {}).get("label", symbol),
        "timeframe": cfg["market"]["timeframe"],
        "source": data_source,
        "last_candle": last_ts,
        "change_pct": round(change_pct, 3),
        "telegram_alert": alert_status,
        "candles": candles,
        "ema_fast": ema_fast_pts,
        "ema_slow": ema_slow_pts,
        "markers": markers,
        "prediction": {
            "decision": signal["side"] if signal else "HOLD",
            "lean_side": lean_side,
            "top_class": label_map.get(pred_class, "HOLD"),
            "confidence": round(pred_prob * 100, 1),
            "threshold": round(threshold * 100, 1),
            "close": round(float(latest_row["close"]), 2),
            "atr": round(float(latest_row["atr"]), 2),
            "rsi": round(float(latest_row["rsi"]), 1),
            "entry": entry,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "sl_distance": round(abs(entry - stop_loss), 2),
            "tp_distance": round(abs(take_profit - entry), 2),
            "risk_reward": f"1:{rr_ratio:g}",
            "position_size": round(signal["position_size"] if signal else ref_plan.position_size, 4),
            "risk_amount": risk_amount,
            "potential_profit": potential_profit,
            "reasons": signal["reasons"]
            if signal
            else [
                f"Model leans {lean_side} (BUY {buy_p}% vs SELL {sell_p}%), waiting for >= {threshold * 100:.0f}% confidence.",
                f"Suggested {lean_side} SL/TP levels are shown on the chart for reference.",
            ],
            "probabilities": prob_dict,
            "is_actionable": signal is not None,
        },
    }


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>savittrading — Gold AI Terminal</title>
  <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
  <style>
    :root {
      --bg: #0b0e14;
      --surface: #131722;
      --surface-2: #1a2030;
      --border: #262e42;
      --text: #e2e8f0;
      --muted: #8b95a8;
      --buy: #089981;
      --sell: #f23645;
      --hold: #f59e0b;
      --accent: #2962ff;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Trebuchet MS", Roboto, Ubuntu, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .topbar {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; padding: 10px 16px;
      background: var(--surface); border-bottom: 1px solid var(--border);
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand h1 { font-size: 15px; font-weight: 700; letter-spacing: 0.2px; }
    .pill {
      display: inline-flex; align-items: center; gap: 6px; font-size: 11px;
      padding: 4px 10px; border-radius: 999px; background: var(--surface-2);
      border: 1px solid var(--border); color: var(--muted);
    }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--buy); }
    .dot.paused { background: var(--hold); }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
    .ctrl { display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--muted); }
    select, input[type="number"] {
      background: var(--bg); color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 5px 8px; font-size: 12px; outline: none;
    }
    input[type="number"] { width: 70px; }
    .btn {
      background: var(--accent); color: #fff; border: none; border-radius: 6px;
      padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    .btn:hover { filter: brightness(1.1); }
    .main {
      flex: 1; display: grid; grid-template-columns: 1fr 340px; min-height: 0;
    }
    @media (max-width: 960px) {
      body { height: auto; overflow: auto; }
      .main { grid-template-columns: 1fr; }
      #chart-wrap { height: 460px; }
    }
    #chart-wrap { position: relative; background: var(--surface); border-right: 1px solid var(--border); min-height: 460px; }
    #chart { width: 100%; height: 100%; }
    .ohlc-overlay {
      position: absolute; top: 10px; left: 12px; z-index: 5; pointer-events: none;
      background: rgba(19, 23, 34, 0.85); padding: 6px 10px; border-radius: 6px;
      border: 1px solid var(--border); font-size: 12px; display: flex; gap: 12px; flex-wrap: wrap;
    }
    .ohlc-overlay span b { color: var(--muted); font-weight: 500; margin-right: 3px; }
    .sidebar {
      background: var(--surface); padding: 14px; overflow-y: auto;
      display: flex; flex-direction: column; gap: 12px;
    }
    .signal-banner {
      padding: 12px; border-radius: 8px; display: flex; justify-content: space-between; align-items: center;
    }
    .signal-banner.BUY { background: rgba(8, 153, 129, 0.16); border: 1px solid var(--buy); }
    .signal-banner.SELL { background: rgba(242, 54, 69, 0.16); border: 1px solid var(--sell); }
    .signal-banner.HOLD { background: rgba(245, 158, 11, 0.12); border: 1px solid var(--hold); }
    .signal-title { font-size: 18px; font-weight: 800; }
    .signal-banner.BUY .signal-title { color: var(--buy); }
    .signal-banner.SELL .signal-title { color: var(--sell); }
    .signal-banner.HOLD .signal-title { color: var(--hold); }
    .signal-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
    .price-row { display: flex; justify-content: space-between; align-items: baseline; }
    .price-big { font-size: 24px; font-weight: 700; font-variant-numeric: tabular-nums; }
    .chg { font-size: 12px; font-weight: 600; }
    .chg.pos { color: var(--buy); }
    .chg.neg { color: var(--sell); }
    .ticket {
      display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
    }
    .t-box {
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px;
      padding: 9px 10px; cursor: pointer; transition: border-color .15s;
    }
    .t-box:hover { border-color: var(--accent); }
    .t-box.full { grid-column: span 2; }
    .t-label { font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }
    .t-val { font-size: 15px; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; }
    .t-val.tp { color: var(--buy); }
    .t-val.sl { color: var(--sell); }
    .t-val.entry { color: #60a5fa; }
    .t-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
    .sec-h { font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }
    .probs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
    .p-card {
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 6px;
      padding: 7px; text-align: center; font-size: 12px;
    }
    .p-bar { height: 4px; background: var(--bg); border-radius: 99px; margin-top: 5px; overflow: hidden; }
    .p-bar > div { height: 100%; }
    ul.reasons { padding-left: 16px; font-size: 12px; line-height: 1.5; color: var(--text); }
    .btn-copy {
      width: 100%; padding: 9px; border-radius: 6px; background: var(--surface-2);
      border: 1px solid var(--border); color: var(--text); font-size: 12px; font-weight: 600; cursor: pointer;
    }
    .btn-copy:hover { border-color: var(--accent); }
  </style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <h1>savittrading • Gold AI</h1>
      <span class="pill"><span id="liveDot" class="dot"></span><span id="statusText">Loading...</span></span>
    </div>
    <div class="controls">
      <div class="ctrl">
        <span>Market</span>
        <span class="pill" style="color:var(--text); font-weight:600;">XAU/USD (Gold)</span>
        <input id="symbol" type="hidden" value="GC=F" />
      </div>
      <div class="ctrl"><span>Bal $</span><input id="balance" type="number" value="1000" min="10" step="100" /></div>
      <div class="ctrl"><span>Risk %</span><input id="riskPct" type="number" value="0.5" min="0.1" max="10" step="0.1" /></div>
      <div class="ctrl"><span>Conf %</span><input id="thresholdPct" type="number" value="48" min="20" max="90" step="1" /></div>
      <label class="ctrl" style="cursor:pointer;"><input id="autoRefresh" type="checkbox" checked /> Auto 30s</label>
      <button class="btn" onclick="loadPrediction()">Refresh</button>
    </div>
  </div>

  <div class="main">
    <div id="chart-wrap">
      <div class="ohlc-overlay" id="ohlcBar">
        <span id="symLabel">XAU/USD 5m</span>
        <span id="ohlcText">O -- H -- L -- C --</span>
      </div>
      <div id="chart"></div>
    </div>

    <aside class="sidebar">
      <div id="signalBanner" class="signal-banner HOLD">
        <div>
          <div id="decisionText" class="signal-title">LOADING</div>
          <div id="decisionSub" class="signal-sub">Waiting for data...</div>
        </div>
        <div style="text-align:right;">
          <div id="confVal" style="font-size:16px; font-weight:700;">--</div>
          <div style="font-size:10px; color:var(--muted);">CONFIDENCE</div>
        </div>
      </div>

      <div class="price-row">
        <div id="closeVal" class="price-big">$--</div>
        <div id="chgVal" class="chg">--</div>
      </div>

      <div class="sec-h">Trade Plan (Click any box to copy)</div>
      <div class="ticket">
        <div class="t-box full" onclick="copyValue('entry')">
          <div class="t-label"><span>ENTRY PRICE</span><span id="rrTag">1:2 R:R</span></div>
          <div id="entryVal" class="t-val entry">$--</div>
        </div>
        <div class="t-box" onclick="copyValue('sl')">
          <div class="t-label"><span>STOP LOSS (SL)</span></div>
          <div id="slVal" class="t-val sl">$--</div>
          <div id="slSub" class="t-sub">Risk: -$--</div>
        </div>
        <div class="t-box" onclick="copyValue('tp')">
          <div class="t-label"><span>TAKE PROFIT (TP)</span></div>
          <div id="tpVal" class="t-val tp">$--</div>
          <div id="tpSub" class="t-sub">Profit: +$--</div>
        </div>
        <div class="t-box">
          <div class="t-label"><span>POSITION SIZE</span></div>
          <div id="sizeVal" class="t-val">-- oz</div>
        </div>
        <div class="t-box">
          <div class="t-label"><span>ATR / RSI</span></div>
          <div id="atrRsiVal" class="t-val" style="font-size:13px;">--</div>
        </div>
      </div>

      <button class="btn-copy" id="copyPlanBtn" onclick="copyFullPlan()">Copy Full Trade Plan</button>

      <div class="sec-h">AI Probabilities</div>
      <div class="probs" id="probsBox"></div>

      <div class="sec-h">Setup Analysis</div>
      <ul class="reasons" id="reasonsList"></ul>
    </aside>
  </div>

  <script>
    const wrap = document.getElementById('chart-wrap');
    const chart = LightweightCharts.createChart(document.getElementById('chart'), {
      layout: { background: { color: '#131722' }, textColor: '#8b95a8' },
      grid: { vertLines: { color: '#1e2433' }, horzLines: { color: '#1e2433' } },
      crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
      timeScale: { timeVisible: true, secondsVisible: false, borderColor: '#262e42' },
      rightPriceScale: { borderColor: '#262e42' },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: '#089981', downColor: '#f23645',
      borderVisible: false, wickUpColor: '#089981', wickDownColor: '#f23645',
      priceFormat: { type: 'price', precision: 2, minMove: 0.01 },
    });
    const emaFastSeries = chart.addLineSeries({
      color: '#38bdf8', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false,
    });
    const emaSlowSeries = chart.addLineSeries({
      color: '#a855f7', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false,
    });

    let priceLines = [];
    let lastPayload = null;

    chart.subscribeCrosshairMove(param => {
      if (!param || !param.time || !param.seriesData) return;
      const bar = param.seriesData.get(candleSeries);
      if (bar) {
        document.getElementById('ohlcText').innerHTML =
          `<b>O</b>${bar.open.toFixed(2)} <b>H</b>${bar.high.toFixed(2)} <b>L</b>${bar.low.toFixed(2)} <b>C</b>${bar.close.toFixed(2)}`;
      }
    });

    function clearPriceLines() {
      priceLines.forEach(l => candleSeries.removePriceLine(l));
      priceLines = [];
    }

    async function loadPrediction() {
      const symbol = encodeURIComponent(document.getElementById('symbol').value || 'GC=F');
      const balance = document.getElementById('balance').value || 1000;
      const riskPct = document.getElementById('riskPct').value || 0.5;
      const thresholdPct = document.getElementById('thresholdPct').value || 48;

      try {
        const res = await fetch(
          `/api/predict?symbol=${symbol}&balance=${balance}&risk_pct=${riskPct}&threshold_pct=${thresholdPct}&refresh=true`
        );
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'API error');
        lastPayload = data;

        document.getElementById('statusText').textContent = `${data.source} • ${data.last_candle}`;
        document.getElementById('liveDot').className = data.source.startsWith('live') ? 'dot' : 'dot paused';
        document.getElementById('symLabel').textContent = `XAU/USD (${data.timeframe})`;

        candleSeries.setData(data.candles);
        candleSeries.setMarkers(data.markers || []);
        emaFastSeries.setData(data.ema_fast);
        emaSlowSeries.setData(data.ema_slow);
        clearPriceLines();

        const lastBar = data.candles[data.candles.length - 1];
        if (lastBar) {
          document.getElementById('ohlcText').innerHTML =
            `<b>O</b>${lastBar.open.toFixed(2)} <b>H</b>${lastBar.high.toFixed(2)} <b>L</b>${lastBar.low.toFixed(2)} <b>C</b>${lastBar.close.toFixed(2)}`;
        }

        const p = data.prediction;
        const banner = document.getElementById('signalBanner');
        banner.className = `signal-banner ${p.decision}`;
        document.getElementById('decisionText').textContent =
          p.is_actionable ? `${p.decision} SIGNAL` : `WAIT (Lean ${p.lean_side})`;
        document.getElementById('decisionSub').textContent =
          p.is_actionable ? 'Actionable setup above threshold' : `Below ${p.threshold}% threshold`;
        document.getElementById('confVal').textContent = `${p.confidence}%`;

        document.getElementById('closeVal').textContent = `$${p.close.toFixed(2)}`;
        const chgEl = document.getElementById('chgVal');
        const sign = data.change_pct >= 0 ? '+' : '';
        chgEl.textContent = `${sign}${data.change_pct.toFixed(3)}%`;
        chgEl.className = `chg ${data.change_pct >= 0 ? 'pos' : 'neg'}`;

        document.getElementById('entryVal').textContent = `$${p.entry.toFixed(2)}`;
        document.getElementById('slVal').textContent = `$${p.stop_loss.toFixed(2)}`;
        document.getElementById('tpVal').textContent = `$${p.take_profit.toFixed(2)}`;
        document.getElementById('slSub').textContent = `-$${p.sl_distance.toFixed(2)} (-$${p.risk_amount})`;
        document.getElementById('tpSub').textContent = `+$${p.tp_distance.toFixed(2)} (+$${p.potential_profit})`;
        document.getElementById('rrTag').textContent = `${p.risk_reward} R:R`;
        document.getElementById('sizeVal').textContent = `${p.position_size} oz`;
        document.getElementById('atrRsiVal').textContent = `$${p.atr.toFixed(2)} / ${p.rsi}`;

        // Always draw Entry, SL, and TP lines on the chart so trader has exact numbers
        const lineStyle = p.is_actionable ? 0 : 2;
        const prefix = p.is_actionable ? '' : 'REF ';
        priceLines.push(candleSeries.createPriceLine({
          price: p.entry, color: '#2962ff', lineWidth: 2, lineStyle, axisLabelVisible: true, title: `${prefix}ENTRY`
        }));
        priceLines.push(candleSeries.createPriceLine({
          price: p.stop_loss, color: '#f23645', lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: `${prefix}SL`
        }));
        priceLines.push(candleSeries.createPriceLine({
          price: p.take_profit, color: '#089981', lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: `${prefix}TP`
        }));

        const colors = { BUY: '#089981', HOLD: '#f59e0b', SELL: '#f23645' };
        document.getElementById('probsBox').innerHTML = ['BUY', 'HOLD', 'SELL'].map(k => {
          const val = p.probabilities[k] ?? 0;
          return `<div class="p-card">
            <div style="color:var(--muted); font-size:10px;">${k}</div>
            <strong>${val}%</strong>
            <div class="p-bar"><div style="width:${val}%; background:${colors[k]};"></div></div>
          </div>`;
        }).join('');

        document.getElementById('reasonsList').innerHTML = p.reasons.map(r => `<li>${r}</li>`).join('');
      } catch (err) {
        document.getElementById('statusText').textContent = `Error: ${err.message}`;
        document.getElementById('liveDot').className = 'dot paused';
      }
    }

    function copyValue(field) {
      if (!lastPayload) return;
      const p = lastPayload.prediction;
      const map = { entry: p.entry, sl: p.stop_loss, tp: p.take_profit };
      navigator.clipboard.writeText(String(map[field].toFixed(2)));
    }

    function copyFullPlan() {
      if (!lastPayload) return;
      const p = lastPayload.prediction;
      const text = `XAU/USD (${lastPayload.timeframe}) | ${p.decision} (Lean ${p.lean_side}, ${p.confidence}%)\nEntry: ${p.entry.toFixed(2)}\nSL: ${p.stop_loss.toFixed(2)}\nTP: ${p.take_profit.toFixed(2)}\nR:R: ${p.risk_reward} | Size: ${p.position_size} oz`;
      navigator.clipboard.writeText(text);
      const btn = document.getElementById('copyPlanBtn');
      btn.textContent = 'Copied!';
      setTimeout(() => btn.textContent = 'Copy Full Trade Plan', 1200);
    }

    const ro = new ResizeObserver(() => {
      chart.applyOptions({ width: wrap.clientWidth, height: wrap.clientHeight });
    });
    ro.observe(wrap);

    loadPrediction();
    setInterval(() => {
      if (document.getElementById('autoRefresh').checked) loadPrediction();
    }, 30000);
  </script>
</body>
</html>"""

export interface CandlePoint {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
}

export interface LinePoint {
  time: number;
  value: number;
}

export interface ChartMarker {
  time: number;
  position: "aboveBar" | "belowBar" | "inBar";
  color: string;
  shape: "arrowUp" | "arrowDown" | "circle" | "square";
  text: string;
}

export interface M5ChartData {
  timeframe: string;
  last_candle: string | null;
  candles: CandlePoint[];
  ema_fast: LinePoint[];
  ema_slow: LinePoint[];
  markers: ChartMarker[];
}

export interface M5EntryData {
  status: "READY" | "WAITING" | "BLOCKED" | "NO_DATA" | string;
  trigger: string | null;
  bos_confirmed: boolean;
  sweep_confirmed: boolean;
  pullback_confirmed: boolean;
  m5_close: number | null;
  m5_ema20: number | null;
  m5_atr: number | null;
  bos_buy_level: number | null;
  bos_sell_level: number | null;
  sweep_buy_level: number | null;
  sweep_sell_level: number | null;
  entry_drift_usd: number | null;
  entry_drift_atr: number | null;
  candle_time: string | null;
  reason: string;
}

export interface SpotQuote {
  bid: number;
  ask: number;
  mid: number;
  spread: number;
  source: string;
}

export interface RiskGuardData {
  allowed: boolean;
  status: "OK" | "BLOCKED" | string;
  blockers: string[];
  warnings: string[];
  limits: {
    max_spread_usd: number;
    max_atr_ratio: number;
    max_daily_loss_pct: number;
    max_consecutive_losses: number;
    max_entry_drift_atr: number;
  };
}

export interface JournalRiskSummary {
  daily_loss_pct: number;
  today_pnl_pct: number;
  consecutive_losses: number;
  closed_trades: number;
  wins: number;
}

export interface Mt5BrokerState {
  account_balance: number | null;
  account_equity: number | null;
  account_currency: string | null;
  account_type: string | null;
  is_demo: boolean | null;
  contract_size: number | null;
  min_lot: number | null;
  lot_step: number | null;
  max_lot: number | null;
  digits: number | null;
  point: number | null;
}

export interface PredictionDetails {
  decision: "BUY" | "SELL" | "HOLD";
  h1_signal: "BUY" | "SELL" | "HOLD";
  action_label: string;
  action_sub: string;
  lean_side: "BUY" | "SELL";
  top_class: string;
  confidence: number;
  threshold: number;
  close: number;
  entry_anchor: string;
  atr: number;
  atr_ratio: number;
  rsi: number;
  h1_trend: string;
  h4_trend: string;
  pd_range_pos_pct: number | null;
  entry: number;
  stop_loss: number;
  take_profit: number;
  sl_distance: number;
  tp_distance: number;
  risk_reward: string;
  position_size: number;
  mt5_lots: number;
  effective_oz: number;
  account_type: string;
  contract_size_oz: number;
  is_size_valid: boolean;
  min_lot_warning: string | null;
  min_lot_risk_amount: number;
  min_lot_risk_pct: number;
  risk_amount: number;
  actual_risk_amount: number;
  actual_risk_pct: number;
  potential_profit: number;
  reasons: string[];
  probabilities: {
    BUY: number;
    SELL: number;
    HOLD: number;
  };
  is_actionable: boolean;
}

export interface PredictResponse {
  model_name: string;
  model_type: string;
  train_dataset: string;
  trained_through_utc: string | null;
  symbol: string;
  label: string;
  timeframe: string;
  source: string;
  m5_source: string | null;
  mt5_connected: boolean;
  mt5_broker: Mt5BrokerState | null;
  last_candle: string;
  change_pct: number;
  telegram_alert: string | null;
  in_session: boolean;
  session_window: string;
  candles: CandlePoint[];
  ema_fast: LinePoint[];
  ema_slow: LinePoint[];
  markers: ChartMarker[];
  m5_entry: M5EntryData | null;
  m5_chart: M5ChartData | null;
  spot_quote: SpotQuote | null;
  basis_offset: number;
  risk_guard: RiskGuardData;
  journal_risk: JournalRiskSummary;
  prediction: PredictionDetails;
}

export interface QuoteResponse {
  ok: boolean;
  quote: SpotQuote | null;
  server_utc_ts: number;
}

export interface JournalEvent {
  event_key?: string;
  logged_at_utc?: string;
  closed_at_utc?: string;
  side?: string;
  decision?: string;
  entry?: number;
  stop_loss?: number;
  take_profit?: number;
  confidence?: number;
  outcome_pct?: number | null;
  pnl_usd?: number | null;
  exit_reason?: string;
  m5_trigger?: string;
  [key: string]: unknown;
}

export interface JournalResponse {
  risk_summary: JournalRiskSummary;
  events: JournalEvent[];
}

export interface TerminalSettings {
  symbol: string;
  balance: number;
  riskPct: number;
  thresholdPct: number;
  accountType: "auto" | "standard" | "cent";
  autoRefresh: boolean;
}

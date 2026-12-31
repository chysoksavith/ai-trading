//+------------------------------------------------------------------+
//|                                                   mt5_bridge.mq5 |
//|  MetaTrader 5 M5 AI Bridge + Chart Overlay (Read-Only / Safe)    |
//|                                                                  |
//|  What it does on your MT5 XAUUSD M5 chart:                       |
//|    1. Pushes live closed M5 & H1 candles, Bid/Ask, broker lot    |
//|       specs, and closed-deal P&L to FastAPI.                     |
//|    2. Polls /api/mt5/signal and draws Entry, SL, TP lines,       |
//|       M5 BUY/SELL arrows, and a live M5 AI HUD right on MT5.     |
//|                                                                  |
//|  Setup in MetaTrader 5:                                          |
//|    1. Tools -> Options -> Expert Advisors -> Allow WebRequest:   |
//|       add  http://127.0.0.1:8000  (or your server URL)           |
//|    2. Copy to MQL5/Experts/, compile in MetaEditor, attach to    |
//|       your broker's XAUUSD (or XAUUSDc) M5 chart.                |
//|    3. Verify on a DEMO account first; this EA does NOT auto-open |
//|       real-money orders.                                         |
//+------------------------------------------------------------------+
#property strict

input string ApiBaseUrl    = "http://127.0.0.1:8000";
input string ApiKey        = "";      // Optional: match MT5_BRIDGE_API_KEY in .env
input string SymbolName    = "";      // Leave empty to use chart symbol (e.g. XAUUSD / XAUUSDc)
input double RiskPct       = 0.5;     // Risk % per trade for MT5 lot sizing
input double ConfidencePct = 58.0;    // Minimum AI confidence % (validated default: 58%)
input bool   DrawOnM5Chart = true;    // Draw Entry/SL/TP lines, M5 arrows, and HUD on MT5 chart
input int    BarsToSendH1  = 1000;    // >= 800 bars eliminates EMA200 & H4 EMA50 warmup drift
input int    BarsToSendM5  = 300;
input int    BrokerUtcOff  = 99;      // 99 = Auto (live TimeCurrent - TimeGMT); or fixed hours (2=EET, 3=EEST)
input int    FallbackOffHr = 2;       // Fallback UTC offset (hours) if first attached during a weekend
input int    IntervalSec   = 15;      // Sync interval in seconds
input int    DealsLookback = 7;       // Sync closed deals from last N days for daily-loss guard

ulong    lastPushMs       = 0;
datetime lastLiveSrvTime  = 0;
int      cachedUtcOffSec  = 0;
bool     hasLiveUtcOff    = false;

int ResolveBrokerUtcOffsetSec()
{
   if(BrokerUtcOff != 99)
      return BrokerUtcOff * 3600;

   datetime srv = TimeCurrent();
   datetime gmt = TimeGMT();
   // Only auto-calibrate when broker server clock is actively ticking (prevents stale Friday time on weekends)
   if(srv > 0 && gmt > 0 && lastLiveSrvTime > 0 && srv > lastLiveSrvTime)
   {
      int diff = (int)(srv - gmt);
      if(diff >= -43200 && diff <= 50400)
      {
         cachedUtcOffSec = (int)MathRound((double)diff / 900.0) * 900;
         hasLiveUtcOff = true;
         GlobalVariableSet("savit_mt5_utc_off_sec", (double)cachedUtcOffSec);
      }
   }
   if(srv > lastLiveSrvTime)
      lastLiveSrvTime = srv;

   if(hasLiveUtcOff)
      return cachedUtcOffSec;
   if(GlobalVariableCheck("savit_mt5_utc_off_sec"))
      return (int)GlobalVariableGet("savit_mt5_utc_off_sec");
   return FallbackOffHr * 3600;
}

string FormatUtcTimestamp(datetime serverTime, int utcOffsetSec)
{
   datetime tsUtc = serverTime - utcOffsetSec;
   string tsStr = TimeToString(tsUtc, TIME_DATE | TIME_MINUTES);
   StringReplace(tsStr, ".", "-");
   return tsStr + ":00Z";
}

bool IsCentCurrency(string currency)
{
   string c = currency;
   StringToUpper(c);
   return (StringFind(c, "USC") >= 0 || StringFind(c, "CENT") >= 0 ||
           StringFind(c, "EUC") >= 0 || StringFind(c, "GBC") >= 0);
}

string BuildClosedDealsJson(string sym, int utcOffsetSec)
{
   datetime nowSrv = TimeCurrent();
   if(nowSrv <= 0 || DealsLookback <= 0)
      return "[]";

   if(!HistorySelect(nowSrv - (DealsLookback * 86400), nowSrv + 3600))
      return "[]";

   int total = HistoryDealsTotal();
   string json = "[";
   int emitted = 0;
   for(int i = 0; i < total; i++)
   {
      ulong ticket = HistoryDealGetTicket(i);
      if(ticket == 0) continue;
      if(HistoryDealGetString(ticket, DEAL_SYMBOL) != sym) continue;

      long entry = HistoryDealGetInteger(ticket, DEAL_ENTRY);
      if(entry != DEAL_ENTRY_OUT && entry != DEAL_ENTRY_INOUT) continue;

      long dealType = HistoryDealGetInteger(ticket, DEAL_TYPE);
      string posSide = (dealType == DEAL_TYPE_SELL) ? "BUY" : ((dealType == DEAL_TYPE_BUY) ? "SELL" : "");
      double netProfit = HistoryDealGetDouble(ticket, DEAL_PROFIT)
                       + HistoryDealGetDouble(ticket, DEAL_SWAP)
                       + HistoryDealGetDouble(ticket, DEAL_COMMISSION)
                       + HistoryDealGetDouble(ticket, DEAL_FEE);
      double vol = HistoryDealGetDouble(ticket, DEAL_VOLUME);
      datetime closeTime = (datetime)HistoryDealGetInteger(ticket, DEAL_TIME);

      if(emitted > 0) json += ",";
      json += "{\"ticket\":" + IntegerToString((long)ticket) + ",";
      json += "\"close_time_utc\":\"" + FormatUtcTimestamp(closeTime, utcOffsetSec) + "\",";
      json += "\"profit_usd\":" + DoubleToString(netProfit, 2) + ",";
      json += "\"volume_lots\":" + DoubleToString(vol, 4) + ",";
      json += "\"side\":\"" + posSide + "\",";
      json += "\"reason\":\"mt5_history\"}";
      emitted++;
   }
   json += "]";
   return json;
}

string BuildJsonPayload(string sym, ENUM_TIMEFRAMES tf, string tfLabel, int count, bool includeDeals)
{
   MqlRates rates[];
   ArraySetAsSeries(rates, false);
   int copied = CopyRates(sym, tf, 1, count, rates); // shift=1 -> CLOSED candles only (zero repaint)
   if(copied <= 0) return "";

   int utcOffsetSec = ResolveBrokerUtcOffsetSec();
   int digits = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   if(digits < 2 || digits > 5) digits = 2;
   double point = SymbolInfoDouble(sym, SYMBOL_POINT);
   if(point <= 0.0) point = 0.01;

   double bid = SymbolInfoDouble(sym, SYMBOL_BID);
   double ask = SymbolInfoDouble(sym, SYMBOL_ASK);
   double balance = AccountInfoDouble(ACCOUNT_BALANCE);
   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   string currency = AccountInfoString(ACCOUNT_CURRENCY);
   bool isDemo = (AccountInfoInteger(ACCOUNT_TRADE_MODE) == ACCOUNT_TRADE_MODE_DEMO);
   double contractSize = SymbolInfoDouble(sym, SYMBOL_TRADE_CONTRACT_SIZE);
   double minLot = SymbolInfoDouble(sym, SYMBOL_VOLUME_MIN);
   double lotStep = SymbolInfoDouble(sym, SYMBOL_VOLUME_STEP);
   double maxLot = SymbolInfoDouble(sym, SYMBOL_VOLUME_MAX);

   string json = "{";
   json += "\"symbol\":\"XAUUSD\",";
   json += "\"timeframe\":\"" + tfLabel + "\",";
   json += "\"bid\":" + DoubleToString(bid, digits) + ",";
   json += "\"ask\":" + DoubleToString(ask, digits) + ",";
   json += "\"digits\":" + IntegerToString(digits) + ",";
   json += "\"point\":" + DoubleToString(point, 5) + ",";
   json += "\"account_balance\":" + DoubleToString(balance, 2) + ",";
   json += "\"account_equity\":" + DoubleToString(equity, 2) + ",";
   json += "\"account_currency\":\"" + currency + "\",";
   json += "\"is_demo\":" + (isDemo ? "true" : "false") + ",";
   json += "\"contract_size\":" + DoubleToString(contractSize, 2) + ",";
   json += "\"min_lot\":" + DoubleToString(minLot, 4) + ",";
   json += "\"lot_step\":" + DoubleToString(lotStep, 4) + ",";
   json += "\"max_lot\":" + DoubleToString(maxLot, 2) + ",";
   if(includeDeals)
      json += "\"closed_deals\":" + BuildClosedDealsJson(sym, utcOffsetSec) + ",";

   json += "\"candles\":[";
   for(int i = 0; i < copied; i++)
   {
      if(i > 0) json += ",";
      double spreadUsd = rates[i].spread * point;
      json += "{\"timestamp\":\"" + FormatUtcTimestamp(rates[i].time, utcOffsetSec) + "\",";
      json += "\"open\":" + DoubleToString(rates[i].open, digits) + ",";
      json += "\"high\":" + DoubleToString(rates[i].high, digits) + ",";
      json += "\"low\":" + DoubleToString(rates[i].low, digits) + ",";
      json += "\"close\":" + DoubleToString(rates[i].close, digits) + ",";
      json += "\"volume\":" + IntegerToString(rates[i].tick_volume) + ",";
      json += "\"spread_usd\":" + DoubleToString(spreadUsd, digits) + "}";
   }
   json += "]}";
   return json;
}

bool PushTimeframe(string sym, ENUM_TIMEFRAMES tf, string tfLabel, int count, bool includeDeals)
{
   string payload = BuildJsonPayload(sym, tf, tfLabel, count, includeDeals);
   if(payload == "") return false;

   char data[];
   char result[];
   string headers = "Content-Type: application/json\r\n";
   if(ApiKey != "")
      headers += "X-API-Key: " + ApiKey + "\r\n";
   string resHeaders;
   StringToCharArray(payload, data, 0, WHOLE_ARRAY, CP_UTF8);
   ArrayResize(data, ArraySize(data) - 1);

   string url = ApiBaseUrl + "/api/mt5/candles";
   int status = WebRequest("POST", url, headers, 5000, data, result, resHeaders);
   if(status != 200)
   {
      Print("MT5 bridge POST ", tfLabel, " failed: HTTP ", status, " err=", GetLastError());
      return false;
   }
   return true;
}

string JsonGetString(string json, string key)
{
   string pat = "\"" + key + "\":\"";
   int pos = StringFind(json, pat);
   if(pos < 0) return "";
   int start = pos + StringLen(pat);
   int end = StringFind(json, "\"", start);
   if(end < 0) return "";
   return StringSubstr(json, start, end - start);
}

double JsonGetDouble(string json, string key)
{
   string pat = "\"" + key + "\":";
   int pos = StringFind(json, pat);
   if(pos < 0) return 0.0;
   int start = pos + StringLen(pat);
   int end = start;
   int n = StringLen(json);
   while(end < n)
   {
      ushort ch = StringGetCharacter(json, end);
      if(ch == ',' || ch == '}' || ch == ' ') break;
      end++;
   }
   return StringToDouble(StringSubstr(json, start, end - start));
}

bool JsonGetBool(string json, string key)
{
   string pat = "\"" + key + "\":true";
   return (StringFind(json, pat) >= 0);
}

void DrawHLine(string name, double price, color clr, ENUM_LINE_STYLE style, int width, string label)
{
   if(price <= 0.0) return;
   if(ObjectFind(0, name) < 0)
      ObjectCreate(0, name, OBJ_HLINE, 0, 0, price);
   ObjectSetDouble(0, name, OBJPROP_PRICE, price);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_STYLE, style);
   ObjectSetInteger(0, name, OBJPROP_WIDTH, width);
   ObjectSetString(0, name, OBJPROP_TEXT, label);
   ObjectSetString(0, name, OBJPROP_TOOLTIP, label);
}

void DrawM5SignalArrow(string sym, string decision, string trigger, string candleTime)
{
   if(decision != "BUY" && decision != "SELL") return;
   datetime barTime = iTime(sym, PERIOD_M5, 1);
   if(barTime <= 0) return;

   string objName = "SAVIT_M5_ARR_" + IntegerToString((long)barTime);
   if(ObjectFind(0, objName) >= 0) return;

   double point = SymbolInfoDouble(sym, SYMBOL_POINT);
   if(point <= 0.0) point = 0.01;
   bool isBuy = (decision == "BUY");
   double price = isBuy ? (iLow(sym, PERIOD_M5, 1) - 35 * point) : (iHigh(sym, PERIOD_M5, 1) + 35 * point);

   ObjectCreate(0, objName, isBuy ? OBJ_ARROW_UP : OBJ_ARROW_DOWN, 0, barTime, price);
   ObjectSetInteger(0, objName, OBJPROP_COLOR, isBuy ? clrLimeGreen : clrTomato);
   ObjectSetInteger(0, objName, OBJPROP_WIDTH, 2);
   ObjectSetString(0, objName, OBJPROP_TOOLTIP, "M5 " + trigger + " " + decision + " @ " + candleTime);
}

void PullAndDrawSignal(string sym)
{
   if(!DrawOnM5Chart) return;

   double rawBal = AccountInfoDouble(ACCOUNT_BALANCE);
   string curr = AccountInfoString(ACCOUNT_CURRENCY);
   double usdBal = IsCentCurrency(curr) ? (rawBal / 100.0) : rawBal;
   if(usdBal <= 0.0) usdBal = 1000.0;

   string url = ApiBaseUrl + "/api/mt5/signal?balance=" + DoubleToString(usdBal, 2)
              + "&risk_pct=" + DoubleToString(RiskPct, 2)
              + "&threshold_pct=" + DoubleToString(ConfidencePct, 1)
              + "&account_type=auto";

   char data[];
   char result[];
   string headers = "";
   if(ApiKey != "")
      headers += "X-API-Key: " + ApiKey + "\r\n";
   string resHeaders;
   ArrayResize(data, 0);

   int status = WebRequest("GET", url, headers, 5000, data, result, resHeaders);
   if(status != 200)
   {
      Comment("savittrading AI [M5] — Waiting for FastAPI at " + ApiBaseUrl + " (HTTP " + IntegerToString(status) + ")");
      return;
   }

   string body = CharArrayToString(result, 0, WHOLE_ARRAY, CP_UTF8);
   string decision    = JsonGetString(body, "decision");
   string actionLabel = JsonGetString(body, "action_label");
   string leanSide    = JsonGetString(body, "lean_side");
   string m5Status    = JsonGetString(body, "m5_status");
   string m5Trigger   = JsonGetString(body, "m5_trigger");
   string m5Time      = JsonGetString(body, "m5_candle_time");
   string acctType    = JsonGetString(body, "account_type");
   string h1Trend     = JsonGetString(body, "h1_trend");
   string h4Trend     = JsonGetString(body, "h4_trend");
   string guardStatus = JsonGetString(body, "guard_status");
   string guardReason = JsonGetString(body, "guard_reason");

   bool isActionable  = JsonGetBool(body, "is_actionable");
   bool isSizeValid   = JsonGetBool(body, "is_size_valid");

   double conf        = JsonGetDouble(body, "confidence");
   double entry       = JsonGetDouble(body, "entry");
   double sl          = JsonGetDouble(body, "stop_loss");
   double tp          = JsonGetDouble(body, "take_profit");
   double lots        = JsonGetDouble(body, "mt5_lots");
   double riskAmt     = JsonGetDouble(body, "actual_risk_amount");
   double riskPctVal  = JsonGetDouble(body, "actual_risk_pct");
   double m5Ema20     = JsonGetDouble(body, "m5_ema20");
   double m5BosLvl    = JsonGetDouble(body, "m5_bos_level");
   double m5SwpLvl    = JsonGetDouble(body, "m5_sweep_level");
   double spreadUsd   = JsonGetDouble(body, "spread_usd");
   double todayPnl    = JsonGetDouble(body, "today_pnl_pct");

   int digits = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   if(digits < 2 || digits > 5) digits = 2;

   string pref = isActionable ? "LIVE " : "REF ";
   DrawHLine("SAVIT_ENTRY", entry, clrDodgerBlue, isActionable ? STYLE_SOLID : STYLE_DOT, isActionable ? 2 : 1, pref + "ENTRY");
   DrawHLine("SAVIT_SL", sl, clrCrimson, STYLE_DASH, isActionable ? 2 : 1, pref + "SL (H1 ATR)");
   DrawHLine("SAVIT_TP", tp, clrMediumSeaGreen, STYLE_DASH, isActionable ? 2 : 1, pref + "TP (1:2)");

   if(isActionable)
      DrawM5SignalArrow(sym, decision, m5Trigger, m5Time);

   string tfWarn = (Period() != PERIOD_M5) ? "\n[TIP] Switch this chart to M5 for M5 execution view!" : "";
   string lotLine = isSizeValid
      ? (DoubleToString(lots, 2) + " lots (" + acctType + ") | Risk: $" + DoubleToString(riskAmt, 2) + " (" + DoubleToString(riskPctVal, 2) + "%)")
      : ("0.00 lots (BELOW MIN LOT — Use Cent acct or higher balance)");
   string trigTxt = (m5Trigger != "") ? (" (" + m5Trigger + ")") : "";

   string hud =
      "=== savittrading AI — M5 Execution (H1 Bias & SL) ===\n"
      + "Action:   " + actionLabel + " | Conf: " + DoubleToString(conf, 1) + "%\n"
      + "M5 State: " + m5Status + trigTxt + " | Lean: " + leanSide + "\n"
      + "M5 Watch: BOS $" + DoubleToString(m5BosLvl, digits)
      + " | Sweep $" + DoubleToString(m5SwpLvl, digits)
      + " | EMA20 $" + DoubleToString(m5Ema20, digits) + "\n"
      + "Trend:    H1 " + h1Trend + " | H4 " + h4Trend + " | Spread: $" + DoubleToString(spreadUsd, 2) + "\n"
      + "Ticket:   Entry $" + DoubleToString(entry, digits)
      + " | SL $" + DoubleToString(sl, digits)
      + " | TP $" + DoubleToString(tp, digits) + "\n"
      + "Volume:   " + lotLine + "\n"
      + "Guard:    " + guardStatus + " (" + guardReason + ") | Today P&L: " + DoubleToString(todayPnl, 2) + "%"
      + tfWarn;

   Comment(hud);
   ChartRedraw(0);
}

void MaybePush(bool force = false)
{
   ulong nowMs = GetTickCount64();
   if(!force && (nowMs - lastPushMs) < (ulong)(IntervalSec * 1000))
      return;
   lastPushMs = nowMs;

   string sym = (SymbolName == "") ? _Symbol : SymbolName;
   PushTimeframe(sym, PERIOD_H1, "1h", BarsToSendH1, false);
   PushTimeframe(sym, PERIOD_M5, "5m", BarsToSendM5, true);
   PullAndDrawSignal(sym);
}

int OnInit()
{
   EventSetTimer(MathMax(5, IntervalSec));
   MaybePush(true);
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   EventKillTimer();
   ObjectDelete(0, "SAVIT_ENTRY");
   ObjectDelete(0, "SAVIT_SL");
   ObjectDelete(0, "SAVIT_TP");
   Comment("");
}

void OnTimer()
{
   MaybePush(false);
}

void OnTick()
{
   MaybePush(false);
}

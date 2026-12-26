//+------------------------------------------------------------------+
//|                                                   mt5_bridge.mq5 |
//|  Pushes live broker XAU/USD M5 & H1 closed candles to FastAPI    |
//|  Setup in MT5:                                                   |
//|    1. Tools -> Options -> Expert Advisors -> Allow WebRequest:   |
//|       add  http://127.0.0.1:8000  (or your dashboard URL)        |
//|    2. Copy to MQL5/Experts/, compile in MetaEditor, attach to    |
//|       your broker's XAUUSD M5 chart.                             |
//+------------------------------------------------------------------+
#property strict

input string ApiBaseUrl   = "http://127.0.0.1:8000";
input string SymbolName   = "";       // Leave empty to use chart symbol (e.g. XAUUSD)
input int    BarsToSend   = 250;
input int    BrokerUtcOff = 2;        // Winter EET=2, Summer EEST=3 (subtracted to UTC)
input int    IntervalSec  = 30;

datetime lastPush = 0;

string BuildJsonPayload(string sym, ENUM_TIMEFRAMES tf, string tfLabel, int count)
{
   MqlRates rates[];
   ArraySetAsSeries(rates, false);
   int copied = CopyRates(sym, tf, 1, count, rates); // shift=1 -> CLOSED candles only
   if(copied <= 0) return "";

   double bid = SymbolInfoDouble(sym, SYMBOL_BID);
   double ask = SymbolInfoDouble(sym, SYMBOL_ASK);

   string json = "{";
   json += "\"symbol\":\"XAUUSD\",";
   json += "\"timeframe\":\"" + tfLabel + "\",";
   json += "\"bid\":" + DoubleToString(bid, 2) + ",";
   json += "\"ask\":" + DoubleToString(ask, 2) + ",";
   json += "\"candles\":[";
   for(int i = 0; i < copied; i++)
   {
      if(i > 0) json += ",";
      datetime tsUtc = rates[i].time - (BrokerUtcOff * 3600);
      string tsStr = TimeToString(tsUtc, TIME_DATE | TIME_MINUTES);
      StringReplace(tsStr, ".", "-");
      json += "{\"timestamp\":\"" + tsStr + ":00Z\",";
      json += "\"open\":" + DoubleToString(rates[i].open, 2) + ",";
      json += "\"high\":" + DoubleToString(rates[i].high, 2) + ",";
      json += "\"low\":" + DoubleToString(rates[i].low, 2) + ",";
      json += "\"close\":" + DoubleToString(rates[i].close, 2) + ",";
      json += "\"volume\":" + IntegerToString(rates[i].tick_volume) + ",";
      json += "\"spread_usd\":" + DoubleToString(rates[i].spread * 0.01, 2) + "}";
   }
   json += "]}";
   return json;
}

void PushTimeframe(string sym, ENUM_TIMEFRAMES tf, string tfLabel)
{
   string payload = BuildJsonPayload(sym, tf, tfLabel, BarsToSend);
   if(payload == "") return;

   char data[];
   char result[];
   string headers = "Content-Type: application/json\r\n";
   string resHeaders;
   StringToCharArray(payload, data, 0, WHOLE_ARRAY, CP_UTF8);
   ArrayResize(data, ArraySize(data) - 1); // strip trailing null byte

   string url = ApiBaseUrl + "/api/mt5/candles";
   int status = WebRequest("POST", url, headers, 5000, data, result, resHeaders);
   if(status != 200)
      Print("MT5 bridge POST ", tfLabel, " failed: HTTP ", status, " err=", GetLastError());
}

void OnTick()
{
   if(TimeCurrent() - lastPush < IntervalSec) return;
   lastPush = TimeCurrent();
   string sym = (SymbolName == "") ? _Symbol : SymbolName;
   PushTimeframe(sym, PERIOD_H1, "1h");
   PushTimeframe(sym, PERIOD_M5, "5m");
}

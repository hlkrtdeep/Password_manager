import json
import sys
import threading
import time
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import websocket
from db import init_db, load_df
from engine import get_top_20_usdt_pairs, run_scan, update_open_positions

SCAN_INTERVAL_SEC = 900       # Re-scan 1D/4H setups every 15 min
DB_WRITE_THROTTLE_SEC = 1.0   # Update SQLite at most once/sec per tick burst

latest_prices = {}
price_lock = threading.Lock()
last_db_write = 0.0
stop_event = threading.Event()


def scanner_loop():
    """Runs the heavier top-20 1D/4H entry scan in the background."""
    while not stop_event.is_set():
        try:
            pairs = run_scan()
            print(f"[SCANNER] Scanned {len(pairs)} pairs for new entries.")
        except Exception as exc:
            print(f"[SCANNER ERR] {exc}")
        stop_event.wait(SCAN_INTERVAL_SEC)


def on_message(ws, message):
    global last_db_write
    try:
        payload = json.loads(message)
        data = payload.get("data", {})
        # Binance miniTicker gives symbol like "BTCUSDT" and close/last price "c"
        raw_sym = data.get("s")
        price_str = data.get("c")
        if not raw_sym or not price_str:
            return

        ccxt_sym = raw_sym[:-4] + "/USDT" if raw_sym.endswith("USDT") else raw_sym
        price = float(price_str)

        with price_lock:
            latest_prices[ccxt_sym] = price
            now = time.monotonic()
            # Throttle SQLite writes to keep disk I/O light while still reacting in ~1s
            if now - last_db_write >= DB_WRITE_THROTTLE_SEC:
                snapshot = dict(latest_prices)
                last_db_write = now
            else:
                snapshot = None

        if snapshot:
            update_open_positions(snapshot)
    except Exception as exc:
        print(f"[WS MSG ERR] {exc}")


def on_error(ws, error):
    print(f"[WS ERR] {error}")


def on_close(ws, close_status_code, close_msg):
    print(f"[WS CLOSED] {close_status_code} {close_msg}")


def on_open(ws):
    print("[WS CONNECTED] Streaming live Binance prices for Top 20 pairs...")


def build_stream_url(symbols):
    # Convert "BTC/USDT" -> "btcusdt@miniTicker"
    streams = [s.replace("/", "").lower() + "@miniTicker" for s in symbols]
    return "wss://stream.binance.com:9443/stream?streams=" + "/".join(streams)


def main():
    init_db()
    top_pairs, _ = get_top_20_usdt_pairs()

    # Always include any currently open positions in the WebSocket stream
    open_pos = load_df("positions")
    if not open_pos.empty:
        for sym in open_pos["symbol"].unique():
            if sym not in top_pairs:
                top_pairs.append(sym)

    print(f"[INIT] Subscribing to {len(top_pairs)} live streams...")
    t = threading.Thread(target=scanner_loop, daemon=True)
    t.start()

    url = build_stream_url(top_pairs)
    while not stop_event.is_set():
        ws = websocket.WebSocketApp(
            url,
            on_open=on_open,
            on_message=on_message,
            on_error=on_error,
            on_close=on_close,
        )
        ws.run_forever(ping_interval=20, ping_timeout=10)
        if not stop_event.is_set():
            print("[WS] Reconnecting in 5s...")
            time.sleep(5)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        stop_event.set()
        print("\nStopped live_ws.py")
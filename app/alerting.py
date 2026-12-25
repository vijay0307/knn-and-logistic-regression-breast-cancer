"""
Alerting loop. Runs inside the API every ALERT_INTERVAL_SECONDS:

  1. run the model checks (monitoring/monitor.py) on the last ALERT_WINDOW_ROWS predictions
  2. run the service checks (p95 latency, error rate) on the last 200 requests
  3. compare with the alerts already open, and record only what CHANGED:
     "firing" when a check starts failing, "resolved" when it recovers
  4. POST the changes to ALERT_WEBHOOK_URL (Slack-compatible {"text": ...}),
     retrying on the next cycle if delivery fails

Assumes ONE worker process: the request window and Prometheus metrics live in memory.
"""
import logging
import sqlite3
import threading
from collections import deque
from datetime import datetime, timezone

import httpx
import numpy as np
from prometheus_client import Gauge

from monitoring.monitor import run

log = logging.getLogger("uvicorn.error")

P95_LATENCY_ALERT = 0.5     # seconds
ERROR_RATE_ALERT = 0.05
MIN_REQUESTS = 20
# With 10 bins, sampling noise alone gives PSI around 0.2 at 50 rows, so automatic alerts wait for more.
MIN_ROWS = 200

OPEN = Gauge("model_alerts_open", "Currently firing alerts", ["severity"])
LIVE = Gauge("model_live_metric", "Live performance from feedback labels", ["metric"])
PSI = Gauge("model_feature_psi", "Drift score per feature", ["feature"])


class Alerter:
    def __init__(self, artifact_dir, db, webhook=None, window_rows=300, interval=60):
        self.artifact_dir, self.db = artifact_dir, db
        self.webhook, self.window_rows, self.interval = webhook, window_rows, interval
        self.requests = deque(maxlen=200)   # (ok, seconds)
        self.last_check = None
        self._lock, self._stop = threading.Lock(), threading.Event()
        with sqlite3.connect(db) as con:
            con.execute("CREATE TABLE IF NOT EXISTS open_alerts "
                        "(key TEXT PRIMARY KEY, category TEXT, severity TEXT, message TEXT, since TEXT)")
            con.execute("CREATE TABLE IF NOT EXISTS alert_events (id INTEGER PRIMARY KEY, ts TEXT, "
                        "status TEXT, key TEXT, severity TEXT, message TEXT, delivered INTEGER)")

    def start(self):
        threading.Thread(target=self._loop, daemon=True, name="alerter").start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.wait(self.interval):
            try:
                self.check()
            except Exception:
                log.exception("Alert check failed; retrying next cycle")

    def _service_checks(self):
        window = list(self.requests)
        if len(window) < MIN_REQUESTS:
            return [], False
        found = []
        p95 = float(np.quantile([s for _, s in window], 0.95))
        errors = sum(not ok for ok, _ in window) / len(window)
        if p95 > P95_LATENCY_ALERT:
            found.append({"key": "service:latency", "category": "service", "severity": "warning",
                          "message": f"p95 latency {p95 * 1000:.0f} ms (limit {P95_LATENCY_ALERT * 1000:.0f} ms)"})
        if errors > ERROR_RATE_ALERT:
            found.append({"key": "service:errors", "category": "service", "severity": "critical",
                          "message": f"Error rate {errors:.0%} (limit {ERROR_RATE_ALERT:.0%})"})
        return found, True

    def check(self):
        with self._lock:
            report = run(self.artifact_dir, self.db, days=30, last_n=self.window_rows, min_rows=MIN_ROWS)
            found, service_ran = self._service_checks()
            found += report["alert_details"]
            # Only categories that had enough data may resolve: "no labels yet" is not a recovery.
            evaluated = set(report["evaluated"]) | ({"service"} if service_ran else set())
            now = datetime.now(timezone.utc).isoformat()
            current = {a["key"]: a for a in found}
            with sqlite3.connect(self.db) as con:
                con.row_factory = sqlite3.Row
                opened = {r["key"]: dict(r) for r in con.execute("SELECT * FROM open_alerts")}
                for key, a in current.items():
                    if key not in opened:
                        self._event(con, now, "firing", a)
                    con.execute("INSERT INTO open_alerts VALUES (?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
                                "severity=excluded.severity, message=excluded.message",
                                (key, a["category"], a["severity"], a["message"], now))
                for key, a in opened.items():
                    if key not in current and a["category"] in evaluated:
                        self._event(con, now, "resolved", a)
                        con.execute("DELETE FROM open_alerts WHERE key=?", (key,))
                still = [r["severity"] for r in con.execute("SELECT severity FROM open_alerts")]
            self.last_check = now
            for sev in ("critical", "warning"):
                OPEN.labels(sev).set(still.count(sev))
            for feature, v in report["feature_drift"].items():
                PSI.labels(feature).set(v["psi"])
            for metric, v in ((report["performance"] or {}).get("live") or {}).items():
                LIVE.labels(metric).set(v)
            self._deliver()
        return self.status()

    @staticmethod
    def _event(con, ts, status, a):
        con.execute("INSERT INTO alert_events (ts, status, key, severity, message, delivered) VALUES (?,?,?,?,?,0)",
                    (ts, status, a["key"], a["severity"], a["message"]))
        log.warning("ALERT %s [%s] %s", status, a["severity"], a["message"])

    def _deliver(self):
        """Send everything undelivered as ONE message, so 20 drifting features don't page 20 times."""
        if not self.webhook:
            return
        with sqlite3.connect(self.db) as con:
            rows = con.execute("SELECT id, status, severity, message FROM alert_events "
                               "WHERE delivered=0 ORDER BY severity, id").fetchall()
        if not rows:
            return
        lines = [f"{'RESOLVED' if s == 'resolved' else sev.upper()}: {m}" for _, s, sev, m in rows]
        more = f"\n...and {len(lines) - 10} more" if len(lines) > 10 else ""
        try:
            httpx.post(self.webhook, json={"text": "Classifier monitoring\n" + "\n".join(lines[:10]) + more},
                       timeout=10).raise_for_status()
        except Exception as e:  # never log the URL: a webhook URL is a secret
            log.error("Alert delivery failed (%s); will retry", type(e).__name__)
            return
        with sqlite3.connect(self.db) as con:
            con.executemany("UPDATE alert_events SET delivered=1 WHERE id=?", [(r[0],) for r in rows])

    def status(self, limit=50):
        with sqlite3.connect(self.db) as con:
            con.row_factory = sqlite3.Row
            opened = [dict(r) for r in con.execute("SELECT * FROM open_alerts ORDER BY severity, key")]
            events = [dict(r) for r in con.execute("SELECT * FROM alert_events ORDER BY id DESC LIMIT ?", (limit,))]
        return {"last_check": self.last_check, "webhook_configured": bool(self.webhook),
                "window_rows": self.window_rows, "open": opened, "events": events}

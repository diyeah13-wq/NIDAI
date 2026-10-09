"""Live capture controller for NIDAI's SOC dashboard.

Wraps the existing capture -> FlowTable -> scorer pipeline (``LiveDetector``)
in a background thread with a thread-safe, pollable snapshot so a UI can render
runtime state without ever touching capture internals or blocking the sniffer.

Two live-ish drivers share one interface:

  * ``start_live(iface)``  - real promiscuous capture with scapy/Npcap.
  * ``start_pcap(path)``   - replay a pcap (clearly reported as REPLAY, not live).

The design goal is honesty: every number in ``snapshot()`` comes from traffic
that was actually captured and scored. Nothing is synthesised.
"""
import os
import threading
import time
from collections import Counter, deque

import numpy as np

from src.config import CLASS_ORDER, SEVERITY
from src.live.capture import packet_to_event
from src.live.detector import LiveDetector, resolve_interface

# How many recent scored flows to retain for the flow table / alert centre.
MAX_ALERTS = 1000
# Traffic-rate history length (seconds).
RATE_WINDOW_S = 180

STATUS_IDLE = "idle"
STATUS_RUNNING = "running"
STATUS_STOPPED = "stopped"
STATUS_ERROR = "error"


def interface_options():
    """Return a list of dicts describing capturable interfaces (never raises)."""
    try:
        from scapy.config import conf
    except Exception as exc:  # pragma: no cover - scapy always importable here
        return [], "scapy unavailable: %s" % exc
    out = []
    try:
        default = conf.iface
        for k, v in conf.ifaces.items():
            name = getattr(v, "name", None) or str(k)
            out.append({
                "name": name,
                "description": getattr(v, "description", "") or "",
                "ip": getattr(v, "ip", "") or "",
                "guid": str(getattr(v, "guid", "") or ""),
                "is_default": (v == default or str(k) == str(default)),
            })
    except Exception as exc:
        return out, "failed to enumerate interfaces: %s" % exc
    out.sort(key=lambda d: (not d["is_default"], d["name"]))
    return out, None


class CaptureController:
    """Owns one LiveDetector + sniffing thread; exposes a safe snapshot()."""

    def __init__(self, scorer, flow_timeout_s=15.0, min_bwd_packets=1,
                 max_alerts=MAX_ALERTS):
        self.scorer = scorer
        self.det = LiveDetector(scorer, flow_timeout_s=flow_timeout_s,
                                min_bwd_packets=min_bwd_packets)
        self.flow_timeout_s = flow_timeout_s
        self.min_bwd_packets = min_bwd_packets
        self.max_alerts = max_alerts

        self._lock = threading.RLock()
        self._status = STATUS_IDLE
        self._mode = None              # "live" | "pcap" | None
        self._error = None
        self._iface_name = None
        self._started_at = None
        self._stopped_at = None
        self._sniffer = None
        self._hb = None
        self._stop_event = threading.Event()

        self._alerts = deque(maxlen=max_alerts)
        self._class_counts = Counter()
        self._severity_counts = Counter()
        self._proto_counts = Counter()
        self._flow_times = deque()          # (epoch, is_attack) for flow rate
        self._packet_times = deque()        # epoch per raw packet for pkt rate
        self._n_raw_packets = 0
        self._n_parse_skipped = 0

    # ---------------------------------------------------------------- state -- #
    @property
    def status(self):
        return self._status

    def is_running(self):
        with self._lock:
            return self._status == STATUS_RUNNING

    def error(self):
        with self._lock:
            return self._error

    # ---------------------------------------------------------------- start -- #
    def start_live(self, iface_query=None):
        """Start live capture. Returns (ok, message)."""
        with self._lock:
            if self._status == STATUS_RUNNING:
                return False, "Capture already running."
            iface = resolve_interface(iface_query)
            self._iface_name = getattr(iface, "name", str(iface))
            self._mode = "live"
            self._error = None
            self._stop_event.clear()
            try:
                from scapy.sendrecv import AsyncSniffer
                self._sniffer = AsyncSniffer(iface=iface, store=0,
                                             prn=self._on_packet)
                self._sniffer.start()
            except Exception as exc:
                self._status = STATUS_ERROR
                self._error = ("Could not start capture on '%s': %s. "
                               "Ensure Npcap is installed and run as "
                               "Administrator." % (self._iface_name, exc))
                return False, self._error
            self._begin()
            self._start_heartbeat()
            return True, "Capturing on %s" % self._iface_name

    def start_pcap(self, pcap_path):
        """Replay a pcap in a background thread (mode='pcap', never called live)."""
        with self._lock:
            if self._status == STATUS_RUNNING:
                return False, "Capture already running."
            if not os.path.exists(pcap_path):
                self._status = STATUS_ERROR
                self._error = "PCAP not found: %s" % pcap_path
                return False, self._error
            self._iface_name = os.path.basename(pcap_path)
            self._mode = "pcap"
            self._error = None
            self._stop_event.clear()
            self._begin()
            self._start_heartbeat()
            t = threading.Thread(target=self._replay_worker,
                                 args=(pcap_path,), daemon=True)
            t.start()
            return True, "Replaying %s" % self._iface_name

    def _begin(self):
        self._status = STATUS_RUNNING
        self._started_at = time.time()
        self._stopped_at = None

    def _start_heartbeat(self):
        def _beat():
            while not self._stop_event.is_set():
                time.sleep(0.5)
                now = time.time()
                with self._lock:
                    alerts = self.det.flush_expired(now, explain=False)
                    self._record(alerts)
        self._hb = threading.Thread(target=_beat, daemon=True)
        self._hb.start()

    def _replay_worker(self, path):
        try:
            from scapy.utils import PcapReader
            with PcapReader(path) as rd:
                for pkt in rd:
                    if self._stop_event.is_set():
                        break
                    ts = getattr(pkt, "time", None)
                    now = float(ts) if ts is not None else time.time()
                    with self._lock:
                        self._n_raw_packets += 1
                        self._packet_times.append(now)
                        alerts = self.det.ingest(pkt, ts=now, explain=False)
                        self._record(alerts)
                    time.sleep(0.004)
        except Exception as exc:
            with self._lock:
                self._error = "Replay error: %s" % exc
        finally:
            self._finish()

    # --------------------------------------------------------------- packet -- #
    def _on_packet(self, pkt):
        ts = getattr(pkt, "time", None)
        now = float(ts) if ts is not None else time.time()
        try:
            with self._lock:
                self._n_raw_packets += 1
                self._packet_times.append(now)
                alerts = self.det.ingest(pkt, ts=now, explain=False)
                self._record(alerts)
                if self._n_raw_packets % 1024 == 0:
                    self._trim(now)
        except Exception as exc:
            with self._lock:
                self._n_parse_skipped += 1
                self._error = "Packet processing error: %s" % exc

    def _trim(self, now):
        """Drop rate-history older than the retention window (caller holds lock)."""
        horizon = now - RATE_WINDOW_S - 5
        for q in (self._packet_times, self._flow_times):
            while q and (q[0][0] if isinstance(q[0], tuple) else q[0]) < horizon:
                q.popleft()

    def _record(self, alerts):
        """Append scored alerts to state. Caller must hold the lock."""
        for a in alerts:
            cls = a["predicted_class"]
            self._class_counts[cls] += 1
            self._severity_counts[a["severity"]] += 1
            self._proto_counts[int(a.get("proto") or 0)] += 1
            self._flow_times.append((time.time(), cls != "BENIGN"))
            self._alerts.append(a)

    # ----------------------------------------------------------------- stop -- #
    def stop(self):
        """Stop capture/replay, flush remaining flows, release resources."""
        with self._lock:
            if self._status != STATUS_RUNNING:
                return False, "Capture is not running."
            self._stop_event.set()
        # Stop the sniffer outside the lock (it may join its own thread).
        if self._sniffer is not None:
            try:
                self._sniffer.stop()
            except Exception:
                pass
            self._sniffer = None
        self._finish()
        return True, "Capture stopped."

    def _finish(self):
        with self._lock:
            try:
                alerts = self.det.flush_all(explain=False)
                self._record(alerts)
            except Exception:
                pass
            self._stopped_at = time.time()
            if self._status == STATUS_RUNNING:
                self._status = STATUS_STOPPED

    # ------------------------------------------------------------ snapshot -- #
    def snapshot(self):
        """Consistent, serialisable copy of all runtime state for the UI."""
        with self._lock:
            now = time.time()
            elapsed = ((self._stopped_at or now) - self._started_at
                       if self._started_at else 0.0)
            alerts = list(self._alerts)
            pkt_rate = self._rate_series(self._packet_times, now)
            flow_rate = self._rate_series(self._flow_times, now)
            attack_rate = self._rate_series(self._flow_times, now,
                                            only_attacks=True)
            return {
                "status": self._status,
                "mode": self._mode,
                "error": self._error,
                "iface": self._iface_name,
                "started_at": self._started_at,
                "stopped_at": self._stopped_at,
                "elapsed_s": elapsed,
                "n_packets": self._n_raw_packets + self._n_parse_skipped,
                "n_flows": self.det.n_flushed,
                "n_active_flows": self.det.table.active_flows() if hasattr(
                    self.det.table, "active_flows") else 0,
                "n_dropped": self.det.n_dropped_unscoreable,
                "n_parse_skipped": self._n_parse_skipped,
                "class_counts": dict(self._class_counts),
                "severity_counts": dict(self._severity_counts),
                "proto_counts": dict(self._proto_counts),
                "alerts": alerts,
                "pkt_rate": pkt_rate,
                "flow_rate": flow_rate,
                "attack_rate": attack_rate,
                "generated_at": now,
            }

    def _rate_series(self, times, now, only_attacks=False):
        """Bucketed per-second counts over the last RATE_WINDOW_S seconds."""
        buckets = {}
        horizon = now - RATE_WINDOW_S
        for item in times:
            ts = item[0] if isinstance(item, tuple) else item
            if ts < horizon:
                continue
            if only_attacks and not (isinstance(item, tuple) and item[1]):
                continue
            b = int(ts)
            buckets[b] = buckets.get(b, 0) + 1
        first = int(now) - RATE_WINDOW_S + 1
        return [(b, buckets.get(b, 0)) for b in range(first, int(now) + 1)]

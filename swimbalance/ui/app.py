import queue
import time
import threading
import io
import json
from typing import Optional

from flask import Flask, render_template, jsonify, Response, send_file
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np

from ..database import Database
from ..ble_manager import BLEManager, MockBLEManager, IMUPacket, BLEAK_AVAILABLE
from ..stroke_detector import (
    BatchStrokeDetector,
    compute_asymmetry_percent,
    asymmetry_label,
)


class SwimBalanceApp:
    def __init__(self, mock_mode: bool = False):
        self.mock_mode = mock_mode

        self.data_queue: queue.Queue[IMUPacket] = queue.Queue()

        self.db = Database()

        if mock_mode or not BLEAK_AVAILABLE:
            self.ble = MockBLEManager(self.data_queue)
        else:
            self.ble = BLEManager(self.data_queue)

        self.active_session_id: Optional[str] = None
        self.session_start_time: Optional[float] = None
        self._raw_data_buffer: list = []
        self._buffer_flush_interval = 100
        self._packets_left: int = 0
        self._packets_right: int = 0

        self._latest_state: dict = {}
        self._state_lock = threading.Lock()

        self.flask_app = Flask(
            __name__,
            template_folder=str(
                __import__("pathlib").Path(__file__).parent / "templates"
            ),
        )
        self._register_routes()

        self.ble.start()

        self._running = True
        self._process_thread = threading.Thread(target=self._process_data_loop, daemon=True)
        self._process_thread.start()

    def _register_routes(self):
        app = self.flask_app

        @app.route("/")
        def index():
            return render_template("connection.html", mock_mode=self.mock_mode)

        @app.route("/session")
        def session_page():
            if not self.active_session_id:
                return render_template("connection.html", mock_mode=self.mock_mode)
            return render_template("session.html")

        @app.route("/history")
        def history_page():
            sessions = self.db.list_sessions()
            return render_template("history.html", sessions=sessions)

        @app.route("/detail/<session_id>")
        def detail_page(session_id):
            session = self.db.get_session(session_id)
            if not session:
                return "Session not found", 404
            label, color = asymmetry_label(session.asymmetry_percent)
            return render_template(
                "detail.html", session=session, asym_label=label, asym_color=color
            )

        @app.route("/api/start_session", methods=["POST"])
        def api_start_session():
            self.start_session()
            return jsonify({"session_id": self.active_session_id})

        @app.route("/api/stop_session", methods=["POST"])
        def api_stop_session():
            self.stop_session()
            return jsonify({"ok": True})

        @app.route("/api/status")
        def api_status():
            with self._state_lock:
                return jsonify(self._latest_state)

        @app.route("/api/stream")
        def api_stream():
            def generate():
                last_sent = {}
                while True:
                    time.sleep(0.25)
                    with self._state_lock:
                        state = dict(self._latest_state)
                    if state != last_sent:
                        yield f"data: {json.dumps(state)}\n\n"
                        last_sent = state

            return Response(
                generate(), mimetype="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        @app.route("/api/export/<session_id>")
        def api_export(session_id):
            csv_data = self.db.export_session_csv(session_id)
            return Response(
                csv_data,
                mimetype="text/csv",
                headers={
                    "Content-Disposition": f"attachment; filename=swimbalance_{session_id[:8]}.csv"
                },
            )

        @app.route("/api/delete/<session_id>", methods=["POST"])
        def api_delete(session_id):
            self.db.delete_session(session_id)
            return jsonify({"ok": True})

        @app.route("/api/chart/<session_id>/<chart_type>")
        def api_chart(session_id, chart_type):
            left_strokes = self.db.get_strokes(session_id, "L")
            right_strokes = self.db.get_strokes(session_id, "R")

            if chart_type == "duration":
                fig = Figure(figsize=(8, 3.5), dpi=100)
                ax = fig.add_subplot(1, 1, 1)
                self._draw_duration_chart(ax, left_strokes, right_strokes)
            elif chart_type == "asymmetry":
                fig = Figure(figsize=(8, 3.5), dpi=100)
                ax = fig.add_subplot(1, 1, 1)
                self._draw_asymmetry_chart(ax, left_strokes, right_strokes)
            elif chart_type in ("gyro_left", "gyro_right"):
                hand = "L" if chart_type == "gyro_left" else "R"
                raw_data = self.db.get_raw_data(session_id, hand)
                strokes = left_strokes if hand == "L" else right_strokes
                label = "Left" if hand == "L" else "Right"
                fig = Figure(figsize=(10, 3.5), dpi=100)
                ax = fig.add_subplot(1, 1, 1)
                self._draw_gyro_signal_chart(ax, raw_data, strokes, label)
            else:
                return "Unknown chart type", 404

            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            buf.seek(0)
            return send_file(buf, mimetype="image/png")

    def _draw_duration_chart(self, ax, left_strokes, right_strokes):
        if left_strokes:
            l_times = [s["end_time_ms"] / 1000.0 for s in left_strokes if s["duration_ms"] > 0]
            l_durs = [s["duration_ms"] / 1000.0 for s in left_strokes if s["duration_ms"] > 0]
            if l_times:
                ax.plot(l_times, l_durs, "o-", markersize=3, label="Left", color="#3498db", alpha=0.8)

        if right_strokes:
            r_times = [s["end_time_ms"] / 1000.0 for s in right_strokes if s["duration_ms"] > 0]
            r_durs = [s["duration_ms"] / 1000.0 for s in right_strokes if s["duration_ms"] > 0]
            if r_times:
                ax.plot(r_times, r_durs, "s-", markersize=3, label="Right", color="#e67e22", alpha=0.8)

        ax.set_ylabel("Stroke Duration (s)")
        ax.set_title("Stroke Duration Over Time")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    def _draw_asymmetry_chart(self, ax, left_strokes, right_strokes):
        if left_strokes and right_strokes:
            l_durs_arr = [s["duration_ms"] for s in left_strokes if s["duration_ms"] > 0]
            r_durs_arr = [s["duration_ms"] for s in right_strokes if s["duration_ms"] > 0]
            l_times_arr = [s["end_time_ms"] / 1000.0 for s in left_strokes if s["duration_ms"] > 0]

            n = min(len(l_durs_arr), len(r_durs_arr))
            if n > 0:
                window = min(5, n)
                asym_values = []
                asym_times = []
                for i in range(n):
                    start = max(0, i - window + 1)
                    l_avg = np.mean(l_durs_arr[start:i + 1])
                    r_avg = np.mean(r_durs_arr[start:i + 1])
                    mean_val = (l_avg + r_avg) / 2.0
                    asym = abs(l_avg - r_avg) / mean_val * 100 if mean_val > 0 else 0
                    asym_values.append(asym)
                    asym_times.append(l_times_arr[i] if i < len(l_times_arr) else i)

                ax.plot(asym_times, asym_values, "-", color="#9b59b6", linewidth=1.5)
                ax.fill_between(asym_times, asym_values, alpha=0.2, color="#9b59b6")
                ax.axhline(y=5, color="#2ecc71", linestyle="--", alpha=0.5, linewidth=0.8)
                ax.axhline(y=10, color="#f1c40f", linestyle="--", alpha=0.5, linewidth=0.8)
                ax.axhline(y=15, color="#e74c3c", linestyle="--", alpha=0.5, linewidth=0.8)

        ax.set_ylabel("Asymmetry (%)")
        ax.set_xlabel("Time (s)")
        ax.set_title("Asymmetry Over Time")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)

    def _draw_gyro_signal_chart(self, ax, raw_data, strokes, hand_label):
        if not raw_data:
            ax.set_title(f"{hand_label} Hand — No data")
            return

        from scipy.signal import butter, filtfilt

        detector = BatchStrokeDetector()
        gyro_key = f"gyro_{detector.gyro_axis}"

        timestamps = np.array([r["timestamp_ms"] for r in raw_data])
        gyro_raw = np.array([r[gyro_key] for r in raw_data])
        t_sec = (timestamps - timestamps[0]) / 1000.0

        nyquist = detector.sample_rate / 2.0
        lp_norm = min(detector.lp_cutoff / nyquist, 0.99)
        b, a = butter(2, lp_norm, btype="low")
        filtered = filtfilt(b, a, gyro_raw)

        ax.plot(t_sec, gyro_raw, color="#3498db", alpha=0.2, linewidth=0.5, label="Raw gyro")
        ax.plot(t_sec, filtered, color="#e74c3c", linewidth=1, label="Filtered")
        ax.axhline(y=0, color="#999", linewidth=0.5)
        ax.axhline(y=detector.hysteresis_dps, color="#2ecc71", linestyle="--",
                    linewidth=0.8, alpha=0.7, label=f"Arm (+{detector.hysteresis_dps})")
        ax.axhline(y=-detector.hysteresis_dps, color="#e67e22", linestyle="--",
                    linewidth=0.8, alpha=0.7, label=f"Fire (-{detector.hysteresis_dps})")

        if strokes:
            stroke_times_sec = [(s["end_time_ms"] - int(timestamps[0])) / 1000.0 for s in strokes]
            stroke_y = []
            for st_sec in stroke_times_sec:
                idx = np.argmin(np.abs(t_sec - st_sec))
                stroke_y.append(filtered[idx])
            ax.scatter(stroke_times_sec, stroke_y, color="#e67e22", s=30, zorder=5, label="Strokes")

        ax.set_ylabel(f"gyro_{detector.gyro_axis} (deg/s)")
        ax.set_xlabel("Time (s)")
        ax.set_title(f"{hand_label} Hand — Gyro Signal & Detected Strokes")
        ax.legend(loc="upper right", fontsize=7)
        ax.grid(True, alpha=0.2)

    def start_session(self):
        self.active_session_id = self.db.create_session()
        self.session_start_time = time.time()
        self._raw_data_buffer = []
        self._packets_left = 0
        self._packets_right = 0

    def stop_session(self):
        if not self.active_session_id:
            return

        self._flush_raw_data()

        session_id = self.active_session_id

        detector = BatchStrokeDetector()

        left_data = self.db.get_raw_data(session_id, "L")
        right_data = self.db.get_raw_data(session_id, "R")

        left_strokes = detector.detect(left_data)
        right_strokes = detector.detect(right_data)

        left_avg = detector.avg_duration_ms(left_strokes)
        right_avg = detector.avg_duration_ms(right_strokes)
        asymmetry = compute_asymmetry_percent(left_avg, right_avg)

        self.db.end_session(
            session_id,
            strokes_left=len(left_strokes),
            strokes_right=len(right_strokes),
            avg_duration_left_ms=left_avg,
            avg_duration_right_ms=right_avg,
            asymmetry_percent=asymmetry,
        )

        if left_strokes:
            self.db.insert_strokes(
                session_id, "L", detector.strokes_to_dicts(left_strokes)
            )
        if right_strokes:
            self.db.insert_strokes(
                session_id, "R", detector.strokes_to_dicts(right_strokes)
            )

        self.active_session_id = None
        self.session_start_time = None
        self._packets_left = 0
        self._packets_right = 0

    def _process_data_loop(self):
        while self._running:
            count = 0
            while count < 50:
                try:
                    packet = self.data_queue.get_nowait()
                except queue.Empty:
                    break
                count += 1

                if self.active_session_id:
                    self._raw_data_buffer.append((
                        self.active_session_id, packet.hand, packet.timestamp_ms,
                        packet.accel_x, packet.accel_y, packet.accel_z,
                        packet.gyro_x, packet.gyro_y, packet.gyro_z,
                    ))
                    if packet.hand == "L":
                        self._packets_left += 1
                    else:
                        self._packets_right += 1

                    if len(self._raw_data_buffer) >= self._buffer_flush_interval:
                        self._flush_raw_data()

                self._update_state(packet)

            time.sleep(0.02)

    def _update_state(self, packet: IMUPacket):
        with self._state_lock:
            hand_key = "left" if packet.hand == "L" else "right"
            self._latest_state[f"{hand_key}_connected"] = True
            self._latest_state[f"{hand_key}_battery"] = packet.battery_percent
            self._latest_state[f"{hand_key}_accel_x"] = round(packet.accel_x, 2)
            self._latest_state[f"{hand_key}_accel_y"] = round(packet.accel_y, 2)
            self._latest_state[f"{hand_key}_accel_z"] = round(packet.accel_z, 2)

            self._latest_state["session_active"] = self.active_session_id is not None

            if self.active_session_id:
                elapsed = int(time.time() - self.session_start_time) if self.session_start_time else 0
                self._latest_state["elapsed_seconds"] = elapsed
                self._latest_state["packets_left"] = self._packets_left
                self._latest_state["packets_right"] = self._packets_right

    def _flush_raw_data(self):
        if self._raw_data_buffer:
            self.db.insert_raw_data_batch(self._raw_data_buffer)
            self._raw_data_buffer = []

    def run(self, host="127.0.0.1", port=5000):
        print(f"SwimBalance running at http://{host}:{port}")
        self.flask_app.run(host=host, port=port, threaded=True)

import numpy as np
from scipy.signal import butter, filtfilt
from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class DetectedStroke:
    timestamp_ms: int
    peak_gyro_dps: float
    duration_ms: int
    stroke_number: int


class BatchStrokeDetector:
    def __init__(
        self,
        gyro_axis: str = "x",
        min_stroke_interval_ms: int = 800,
        hysteresis_dps: float = 20.0,
        lp_cutoff: float = 3.0,
        sample_rate: float = 50.0,
    ):
        self.gyro_axis = gyro_axis
        self.min_stroke_interval_ms = min_stroke_interval_ms
        self.hysteresis_dps = hysteresis_dps
        self.lp_cutoff = lp_cutoff
        self.sample_rate = sample_rate

    def detect(self, raw_data: List[Dict]) -> List[DetectedStroke]:
        if len(raw_data) < 10:
            return []

        timestamps = np.array([r["timestamp_ms"] for r in raw_data])
        gyro_key = f"gyro_{self.gyro_axis}"
        gyro_raw = np.array([r[gyro_key] for r in raw_data])

        nyquist = self.sample_rate / 2.0
        lp_norm = min(self.lp_cutoff / nyquist, 0.99)
        b, a = butter(2, lp_norm, btype="low")
        filtered = filtfilt(b, a, gyro_raw)

        strokes: List[DetectedStroke] = []
        armed = False
        peak_val = 0.0
        last_stroke_time = -1
        stroke_counter = 0

        for i in range(len(filtered)):
            val = filtered[i]
            t_ms = int(timestamps[i])

            if not armed:
                if val >= self.hysteresis_dps:
                    armed = True
                    peak_val = val
            else:
                if val > peak_val:
                    peak_val = val

                if val <= -self.hysteresis_dps:
                    armed = False

                    time_since_last = (
                        t_ms - last_stroke_time
                        if last_stroke_time >= 0
                        else self.min_stroke_interval_ms
                    )

                    if time_since_last >= self.min_stroke_interval_ms:
                        stroke_counter += 1
                        duration_ms = (
                            t_ms - last_stroke_time
                            if last_stroke_time >= 0
                            else 0
                        )
                        strokes.append(DetectedStroke(
                            timestamp_ms=t_ms,
                            peak_gyro_dps=peak_val,
                            duration_ms=duration_ms,
                            stroke_number=stroke_counter,
                        ))
                        last_stroke_time = t_ms
                        peak_val = 0.0

        return strokes

    @staticmethod
    def strokes_to_dicts(strokes: List[DetectedStroke]) -> List[Dict[str, Any]]:
        result = []
        for i, s in enumerate(strokes):
            start_ms = strokes[i - 1].timestamp_ms if i > 0 else s.timestamp_ms
            result.append({
                "stroke_number": s.stroke_number,
                "start_time_ms": start_ms,
                "end_time_ms": s.timestamp_ms,
                "duration_ms": s.duration_ms,
                "peak_accel_g": s.peak_gyro_dps,
            })
        return result

    @staticmethod
    def avg_duration_ms(strokes: List[DetectedStroke]) -> float:
        durations = [s.duration_ms for s in strokes if s.duration_ms > 0]
        if not durations:
            return 0.0
        return sum(durations) / len(durations)


def compute_asymmetry_percent(avg_left_ms: float, avg_right_ms: float) -> float:
    mean = (avg_left_ms + avg_right_ms) / 2.0
    if mean == 0:
        return 0.0
    return abs(avg_left_ms - avg_right_ms) / mean * 100.0


def asymmetry_label(percent: float) -> tuple:
    if percent < 5:
        return "Excellent", "#2ecc71"
    elif percent < 10:
        return "Good", "#f1c40f"
    elif percent < 15:
        return "Moderate", "#e67e22"
    else:
        return "Significant", "#e74c3c"

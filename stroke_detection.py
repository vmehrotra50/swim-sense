import math
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from dataclasses import dataclass, field
from stream_simulator import IMUSample
from typing import List, Optional


@dataclass
class Stroke:
    timestamp: float
    peak_accel: float
    duration: float
    accel_integral: float = 0.0


@dataclass
class StaticStrokeDetector:
    min_stroke_interval: float = 2.0
    accel_threshold: float = 4.0
    cutoff_hz: float = 3.0
    filter_order: int = 2

    _strokes: List[Stroke] = field(default_factory=list, init=False)

    @property
    def strokes(self) -> List[Stroke]:
        return self._strokes

    @property
    def stroke_count(self) -> int:
        return len(self._strokes)

    def detect(self, samples: List[IMUSample]) -> List[Stroke]:
        self._strokes.clear()
        if len(samples) < 4:
            return []

        timestamps = np.array([s.timestamp for s in samples])
        magnitudes = np.array([math.sqrt(s.x**2 + s.y**2 + s.z**2) for s in samples])

        dt = np.median(np.diff(timestamps))
        fs = 1.0 / dt

        nyquist = fs / 2.0
        normalized_cutoff = min(self.cutoff_hz / nyquist, 0.99)
        b, a = butter(self.filter_order, normalized_cutoff, btype="low")
        filtered = filtfilt(b, a, magnitudes)

        min_distance = max(1, int(self.min_stroke_interval * fs))

        peak_indices, properties = find_peaks(
            filtered,
            height=self.accel_threshold,
            distance=min_distance,
            prominence=1.0,
        )

        prev_time = -1.0
        prev_idx = 0
        for i, idx in enumerate(peak_indices):
            t = timestamps[idx]
            duration = (t - prev_time) if prev_time >= 0 else 0.0

            start = prev_idx if i > 0 else 0
            segment_t = timestamps[start:idx + 1]
            segment_mag = magnitudes[start:idx + 1]
            accel_integral = float(np.trapezoid(segment_mag, segment_t)) if len(segment_t) > 1 else 0.0

            self._strokes.append(Stroke(
                timestamp=t,
                peak_accel=filtered[idx],
                duration=duration,
                accel_integral=accel_integral,
            ))
            prev_time = t
            prev_idx = idx

        return self._strokes

    def reset(self):
        self._strokes.clear()


@dataclass
class StreamingStrokeDetector:
    min_stroke_interval: float = 2.0
    accel_threshold: float = 4.0
    filter_alpha: float = 0.10

    _filtered_mag: float = field(default=0.0, init=False)
    _prev_filtered: float = field(default=0.0, init=False)
    _prev_prev_filtered: float = field(default=0.0, init=False)
    _last_stroke_time: float = field(default=-1.0, init=False)
    _strokes: List[Stroke] = field(default_factory=list, init=False)
    _running_integral: float = field(default=0.0, init=False)
    _prev_mag: float = field(default=0.0, init=False)
    _prev_timestamp: float = field(default=-1.0, init=False)

    @property
    def strokes(self) -> List[Stroke]:
        return self._strokes

    @property
    def stroke_count(self) -> int:
        return len(self._strokes)

    def process_sample(self, sample: IMUSample) -> Optional[Stroke]:
        mag = math.sqrt(sample.x**2 + sample.y**2 + sample.z**2)

        if self._prev_timestamp >= 0:
            dt = sample.timestamp - self._prev_timestamp
            self._running_integral += 0.5 * (mag + self._prev_mag) * dt
        self._prev_mag = mag
        self._prev_timestamp = sample.timestamp

        self._filtered_mag = self.filter_alpha * mag + (1 - self.filter_alpha) * self._filtered_mag

        detected_stroke = None

        if (
            self._prev_filtered > self._prev_prev_filtered
            and self._prev_filtered > self._filtered_mag
            and self._prev_filtered > self.accel_threshold
        ):
            time_since_last = sample.timestamp - self._last_stroke_time if self._last_stroke_time >= 0 else float("inf")

            if time_since_last >= self.min_stroke_interval:
                duration = time_since_last if self._last_stroke_time >= 0 else 0.0
                detected_stroke = Stroke(
                    timestamp=sample.timestamp,
                    peak_accel=self._prev_filtered,
                    duration=duration,
                    accel_integral=self._running_integral,
                )
                self._strokes.append(detected_stroke)
                self._last_stroke_time = sample.timestamp
                self._running_integral = 0.0

        self._prev_prev_filtered = self._prev_filtered
        self._prev_filtered = self._filtered_mag

        return detected_stroke

    def process_chunk(self, samples: List[IMUSample]) -> List[Stroke]:
        detected = []
        for s in samples:
            stroke = self.process_sample(s)
            if stroke is not None:
                detected.append(stroke)
        return detected

    def reset(self):
        self._filtered_mag = 0.0
        self._prev_filtered = 0.0
        self._prev_prev_filtered = 0.0
        self._last_stroke_time = -1.0
        self._strokes.clear()
        self._running_integral = 0.0
        self._prev_mag = 0.0
        self._prev_timestamp = -1.0


StrokeDetector = StreamingStrokeDetector

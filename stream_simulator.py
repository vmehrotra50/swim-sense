import csv
import time
from dataclasses import dataclass
from typing import List

@dataclass
class IMUSample:
    timestamp: float
    x: float
    y: float
    z: float


def read_imu_csv(filepath: str) -> List[IMUSample]:
    samples = []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        first_ts = None
        for row in reader:
            raw_ts = float(row["timestamp"])
            if first_ts is None:
                first_ts = raw_ts
            t_sec = (raw_ts - first_ts) / 1_000_000.0
            samples.append(IMUSample(
                timestamp=t_sec,
                x=float(row["x"]),
                y=float(row["y"]),
                z=float(row["z"]),
            ))
    return samples


def stream_imu(filepath: str, chunk_size: int = 1, realtime: bool = False):
    samples = read_imu_csv(filepath)

    for i in range(0, len(samples), chunk_size):
        chunk = samples[i : i + chunk_size]
        yield chunk

        if realtime and i + chunk_size < len(samples):
            dt = samples[min(i + chunk_size, len(samples) - 1)].timestamp - samples[i].timestamp
            if dt > 0:
                time.sleep(dt)


def stream_dual_imu(left_path: str, right_path: str, chunk_size: int = 1, realtime: bool = False):
    left_samples = read_imu_csv(left_path)
    right_samples = read_imu_csv(right_path)

    n = min(len(left_samples), len(right_samples))

    for i in range(0, n, chunk_size):
        left_chunk = left_samples[i : i + chunk_size]
        right_chunk = right_samples[i : i + chunk_size]
        yield left_chunk, right_chunk

        if realtime and i + chunk_size < n:
            dt = left_samples[min(i + chunk_size, n - 1)].timestamp - left_samples[i].timestamp
            if dt > 0:
                time.sleep(dt)

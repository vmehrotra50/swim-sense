import sys
import math
import argparse
from typing import List, Tuple

import matplotlib.pyplot as plt

from stream_simulator import stream_dual_imu, read_imu_csv, IMUSample
from stroke_detection import StreamingStrokeDetector, StaticStrokeDetector
from stroke_metrics import compute_asymmetry, format_report


def compute_magnitudes(samples: List[IMUSample]) -> Tuple[List[float], List[float]]:
    times = [s.timestamp for s in samples]
    mags = [math.sqrt(s.x**2 + s.y**2 + s.z**2) for s in samples]
    return times, mags


def run_analysis(left_path: str, right_path: str, mode: str = "static", chunk_size: int = 10):
    left_samples = read_imu_csv(left_path)
    right_samples = read_imu_csv(right_path)

    if mode == "static":
        print("Running static (batch) stroke detection...")
        left_detector = StaticStrokeDetector()
        right_detector = StaticStrokeDetector()
        left_detector.detect(left_samples)
        right_detector.detect(right_samples)
    else:
        print("Streaming IMU data and detecting strokes...")
        left_detector = StreamingStrokeDetector()
        right_detector = StreamingStrokeDetector()
        for left_chunk, right_chunk in stream_dual_imu(left_path, right_path, chunk_size=chunk_size):
            left_detector.process_chunk(left_chunk)
            right_detector.process_chunk(right_chunk)

    print(f"Left arm:  {left_detector.stroke_count} strokes detected")
    print(f"Right arm: {right_detector.stroke_count} strokes detected")

    report = compute_asymmetry(left_detector.strokes, right_detector.strokes)
    print(format_report(report))

    left_times, left_mags = compute_magnitudes(left_samples)
    right_times, right_mags = compute_magnitudes(right_samples)

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

    ax1 = axes[0]
    ax1.plot(left_times, left_mags, alpha=0.7, linewidth=0.8, label="Accel magnitude")
    if left_detector.strokes:
        stroke_times = [s.timestamp for s in left_detector.strokes]
        stroke_peaks = [s.peak_accel for s in left_detector.strokes]
        ax1.scatter(stroke_times, stroke_peaks, c="red", s=30, zorder=5, label="Detected strokes")
    ax1.axhline(y=left_detector.accel_threshold, color="gray", linestyle="--", alpha=0.5, label="Threshold")
    ax1.set_ylabel("Accel (m/s²)")
    ax1.set_title("Left Wrist")
    ax1.legend(loc="upper right")

    ax2 = axes[1]
    ax2.plot(right_times, right_mags, alpha=0.7, linewidth=0.8, color="tab:orange", label="Accel magnitude")
    if right_detector.strokes:
        stroke_times = [s.timestamp for s in right_detector.strokes]
        stroke_peaks = [s.peak_accel for s in right_detector.strokes]
        ax2.scatter(stroke_times, stroke_peaks, c="red", s=30, zorder=5, label="Detected strokes")
    ax2.axhline(y=right_detector.accel_threshold, color="gray", linestyle="--", alpha=0.5, label="Threshold")
    ax2.set_ylabel("Accel (m/s²)")
    ax2.set_title("Right Wrist")
    ax2.legend(loc="upper right")

    ax3 = axes[2]
    if len(left_detector.strokes) > 1:
        l_times = [s.timestamp for s in left_detector.strokes[1:]]
        l_durations = [s.duration for s in left_detector.strokes[1:]]
        ax3.plot(l_times, l_durations, "o-", markersize=4, label="Left", alpha=0.8)
    if len(right_detector.strokes) > 1:
        r_times = [s.timestamp for s in right_detector.strokes[1:]]
        r_durations = [s.duration for s in right_detector.strokes[1:]]
        ax3.plot(r_times, r_durations, "s-", markersize=4, label="Right", color="tab:orange", alpha=0.8)
    ax3.set_ylabel("Stroke Duration (s)")
    ax3.set_title("Stroke Duration Over Time")
    ax3.legend(loc="upper right")

    ax4 = axes[3]
    if len(left_detector.strokes) > 1:
        l_times = [s.timestamp for s in left_detector.strokes[1:]]
        l_effort = [s.accel_integral for s in left_detector.strokes[1:]]
        ax4.plot(l_times, l_effort, "o-", markersize=4, label="Left", alpha=0.8)
    if len(right_detector.strokes) > 1:
        r_times = [s.timestamp for s in right_detector.strokes[1:]]
        r_effort = [s.accel_integral for s in right_detector.strokes[1:]]
        ax4.plot(r_times, r_effort, "s-", markersize=4, label="Right", color="tab:orange", alpha=0.8)
    ax4.set_ylabel("Stroke Effort (m/s)")
    ax4.set_xlabel("Time (s)")
    ax4.set_title("Stroke Effort (Accel Integral) Over Time")
    ax4.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig("stroke_analysis.png", dpi=150)
    print("\nPlot saved to stroke_analysis.png")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Freestyle stroke analysis from wrist IMU data")
    parser.add_argument("left_csv", help="Path to left wrist IMU CSV")
    parser.add_argument("right_csv", help="Path to right wrist IMU CSV")
    parser.add_argument("--mode", choices=["static", "streaming"], default="static",
                        help="Detection mode: 'static' (batch, better accuracy) or 'streaming' (causal, real-time)")
    parser.add_argument("--chunk-size", type=int, default=10, help="Samples per streaming chunk (default: 10)")
    args = parser.parse_args()

    run_analysis(args.left_csv, args.right_csv, mode=args.mode, chunk_size=args.chunk_size)

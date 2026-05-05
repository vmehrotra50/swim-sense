from dataclasses import dataclass
from stroke_detection import Stroke
from typing import List


@dataclass
class ArmMetrics:
    stroke_count: int
    avg_duration: float
    stroke_rate: float
    avg_peak_accel: float
    avg_accel_integral: float
    total_time: float


@dataclass
class AsymmetryReport:
    left: ArmMetrics
    right: ArmMetrics
    duration_asymmetry: float
    intensity_asymmetry: float
    effort_asymmetry: float
    count_asymmetry: float
    dominant_arm: str


def compute_arm_metrics(strokes: List[Stroke]) -> ArmMetrics:
    if len(strokes) == 0:
        return ArmMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0)

    durations = [s.duration for s in strokes if s.duration > 0]
    avg_duration = sum(durations) / len(durations) if durations else 0.0

    stroke_rate = (60.0 / avg_duration) if avg_duration > 0 else 0.0

    avg_peak = sum(s.peak_accel for s in strokes) / len(strokes)

    integrals = [s.accel_integral for s in strokes[1:]] if len(strokes) > 1 else []
    avg_integral = sum(integrals) / len(integrals) if integrals else 0.0

    total_time = strokes[-1].timestamp - strokes[0].timestamp if len(strokes) > 1 else 0.0

    return ArmMetrics(
        stroke_count=len(strokes),
        avg_duration=avg_duration,
        stroke_rate=stroke_rate,
        avg_peak_accel=avg_peak,
        avg_accel_integral=avg_integral,
        total_time=total_time,
    )


def percent_asymmetry(a: float, b: float) -> float:
    denom = max(a, b)
    if denom == 0:
        return 0.0
    return 100.0 * (a - b) / denom


def compute_asymmetry(left_strokes: List[Stroke], right_strokes: List[Stroke]) -> AsymmetryReport:
    left = compute_arm_metrics(left_strokes)
    right = compute_arm_metrics(right_strokes)

    duration_asym = percent_asymmetry(left.avg_duration, right.avg_duration)
    intensity_asym = percent_asymmetry(left.avg_peak_accel, right.avg_peak_accel)
    effort_asym = percent_asymmetry(left.avg_accel_integral, right.avg_accel_integral)
    count_asym = percent_asymmetry(left.stroke_count, right.stroke_count)

    if left.avg_accel_integral > right.avg_accel_integral:
        dominant = "left"
    elif right.avg_accel_integral > left.avg_accel_integral:
        dominant = "right"
    else:
        dominant = "even"

    return AsymmetryReport(
        left=left,
        right=right,
        duration_asymmetry=duration_asym,
        intensity_asymmetry=intensity_asym,
        effort_asymmetry=effort_asym,
        count_asymmetry=count_asym,
        dominant_arm=dominant,
    )


def format_report(report: AsymmetryReport) -> str:
    lines = [
        "=" * 50,
        "       SWIM STROKE ANALYSIS REPORT",
        "=" * 50,
        "",
        "--- Left Arm ---",
        f"  Strokes:         {report.left.stroke_count}",
        f"  Avg Duration:    {report.left.avg_duration:.3f} s",
        f"  Stroke Rate:     {report.left.stroke_rate:.1f} strokes/min",
        f"  Avg Peak Accel:  {report.left.avg_peak_accel:.2f} m/s^2",
        f"  Avg Stroke Effort: {report.left.avg_accel_integral:.2f} m/s",
        "",
        "--- Right Arm ---",
        f"  Strokes:         {report.right.stroke_count}",
        f"  Avg Duration:    {report.right.avg_duration:.3f} s",
        f"  Stroke Rate:     {report.right.stroke_rate:.1f} strokes/min",
        f"  Avg Peak Accel:  {report.right.avg_peak_accel:.2f} m/s^2",
        f"  Avg Stroke Effort: {report.right.avg_accel_integral:.2f} m/s",
        "",
        "--- Asymmetry ---",
        f"  Duration:        {report.duration_asymmetry:+.1f}% (positive = left slower)",
        f"  Intensity:       {report.intensity_asymmetry:+.1f}% (positive = left stronger)",
        f"  Stroke Effort:   {report.effort_asymmetry:+.1f}% (positive = left more effort)",
        f"  Stroke Count:    {report.count_asymmetry:+.1f}% (positive = more left strokes)",
        f"  Dominant Arm:    {report.dominant_arm}",
        "",
        "=" * 50,
    ]
    return "\n".join(lines)

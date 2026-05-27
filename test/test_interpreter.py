"""
Tests for ecg-interpreter
==========================
Uses synthetic ECG signals to verify interpretation logic.
Run with:  python -m pytest tests/ -v
       or: python tests/test_interpreter.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from ecg_interpreter import ECGSignalProcessor, ECGInterpreter


# ──────────────────────────────────────────────────────────────────────────────
# Synthetic ECG generator
# ──────────────────────────────────────────────────────────────────────────────

def generate_synthetic_ecg(
    heart_rate: float = 75,
    duration_sec: float = 10,
    sampling_rate: int = 500,
    pr_ms: float = 160,
    qrs_ms: float = 80,
    qt_ms: float = 380,
    st_offset_mv: float = 0.0,
    noise_level: float = 0.02,
) -> np.ndarray:
    """
    Generate a realistic synthetic ECG signal (Lead II morphology).

    Each beat consists of:
      P wave  : Gaussian bump before QRS
      Q wave  : small negative deflection
      R wave  : tall positive spike
      S wave  : small negative deflection
      T wave  : broader positive bump
      ST      : flat segment with optional offset

    Parameters
    ----------
    heart_rate    : bpm
    duration_sec  : total length in seconds
    sampling_rate : Hz
    pr_ms         : PR interval in ms
    qrs_ms        : QRS duration in ms
    qt_ms         : QT interval in ms
    st_offset_mv  : ST elevation (+) or depression (-) in mV
    noise_level   : Gaussian noise amplitude in mV
    """
    fs       = sampling_rate
    n        = int(duration_sec * fs)
    signal   = np.zeros(n)
    rr_sec   = 60.0 / heart_rate
    rr_samp  = int(rr_sec * fs)

    # Convert intervals to samples
    pr_samp  = int(pr_ms  / 1000 * fs)
    qrs_samp = int(qrs_ms / 1000 * fs)
    qt_samp  = int(qt_ms  / 1000 * fs)

    beat_start = int(0.2 * fs)   # start first beat 200ms into recording

    while beat_start + rr_samp < n:
        r = beat_start + pr_samp    # R-peak position

        # ── P wave: Gaussian, amplitude 0.15 mV, width ~40ms ──
        p_center = beat_start + pr_samp // 2
        p_width  = int(0.04 * fs)
        for i in range(max(0, p_center - 2*p_width), min(n, p_center + 2*p_width)):
            signal[i] += 0.15 * np.exp(-0.5 * ((i - p_center) / p_width) ** 2)

        # ── Q wave: small negative, 10ms before R ──
        q = r - int(0.01 * fs)
        if 0 <= q < n:
            signal[q] -= 0.1

        # ── R wave: tall positive spike, amplitude 1.0 mV ──
        if 0 <= r < n:
            signal[r] += 1.0
            if r-1 >= 0: signal[r-1] += 0.5
            if r+1 <  n: signal[r+1] += 0.5

        # ── S wave: negative deflection after R ──
        s = r + int(0.02 * fs)
        if 0 <= s < n:
            signal[s] -= 0.15

        # ── ST segment: flat at st_offset_mv level ──
        st_start = s + int(0.01 * fs)
        st_end   = r + qt_samp - int(0.08 * fs)
        for i in range(max(0, st_start), min(n, st_end)):
            signal[i] += st_offset_mv

        # ── T wave: broad Gaussian, amplitude 0.3 mV ──
        t_center = r + int(qt_samp * 0.7)
        t_width  = int(0.06 * fs)
        for i in range(max(0, t_center - 2*t_width), min(n, t_center + 2*t_width)):
            signal[i] += 0.3 * np.exp(-0.5 * ((i - t_center) / t_width) ** 2)

        beat_start += rr_samp

    # Add Gaussian noise
    signal += np.random.normal(0, noise_level, n)
    return signal


# ──────────────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────────────

def run_test(label, signal, fs=500, expected_keywords=None, patient_sex="male"):
    """Helper to run one test case and print results."""
    print(f"\n{'='*60}")
    print(f"  TEST: {label}")
    print(f"{'='*60}")

    processor   = ECGSignalProcessor(sampling_rate=fs)
    params      = processor.process_array(signal)
    interpreter = ECGInterpreter()
    result      = interpreter.interpret(params, patient_sex=patient_sex)
    interpreter.print_full_report(result)

    if expected_keywords:
        passed = all(kw.lower() in result.summary.lower() for kw in expected_keywords)
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"\n  Keywords check {status}")
        for kw in expected_keywords:
            found = kw.lower() in result.summary.lower()
            print(f"    {'✓' if found else '✗'}  '{kw}'")

    return result


if __name__ == "__main__":
    np.random.seed(42)

    # ── Test 1: Normal sinus rhythm ───────────────────────────────────────────
    run_test(
        label            = "Normal Sinus Rhythm (75 bpm)",
        signal           = generate_synthetic_ecg(heart_rate=75, noise_level=0.01),
        expected_keywords= ["Normal Rate", "Regular rhythm", "Normal PR", "Normal QRS"],
    )

    # ── Test 2: Bradycardia ───────────────────────────────────────────────────
    run_test(
        label            = "Bradycardia (45 bpm)",
        signal           = generate_synthetic_ecg(heart_rate=45, noise_level=0.01),
        expected_keywords= ["Bradycardia"],
    )

    # ── Test 3: Tachycardia ───────────────────────────────────────────────────
    run_test(
        label            = "Tachycardia (130 bpm)",
        signal           = generate_synthetic_ecg(heart_rate=130, noise_level=0.01),
        expected_keywords= ["Tachycardia"],
    )

    # ── Test 4: 1st Degree AV Block (prolonged PR) ───────────────────────────
    run_test(
        label            = "1st Degree AV Block (PR = 240 ms)",
        signal           = generate_synthetic_ecg(heart_rate=65, pr_ms=240, noise_level=0.01),
        expected_keywords= ["AV Block"],
    )

    # ── Test 5: Wide QRS (Bundle Branch Block) ────────────────────────────────
    run_test(
        label            = "Wide QRS — Bundle Branch Block (QRS = 130 ms)",
        signal           = generate_synthetic_ecg(heart_rate=70, qrs_ms=130, noise_level=0.01),
        expected_keywords= ["Bundle Branch Block"],
    )

    # ── Test 6: ST Elevation (STEMI) ─────────────────────────────────────────
    run_test(
        label            = "ST Elevation — STEMI suspect (+0.25 mV)",
        signal           = generate_synthetic_ecg(heart_rate=90, st_offset_mv=0.25, noise_level=0.01),
        expected_keywords= ["STEMI", "critical"],
    )

    # ── Test 7: ST Depression (Ischemia) ─────────────────────────────────────
    run_test(
        label            = "ST Depression — Ischemia (-0.15 mV)",
        signal           = generate_synthetic_ecg(heart_rate=80, st_offset_mv=-0.15, noise_level=0.01),
        expected_keywords= ["Depression", "ischemi"],
    )

    # ── Test 8: Prolonged QTc ─────────────────────────────────────────────────
    run_test(
        label            = "Prolonged QTc (QT = 520 ms)",
        signal           = generate_synthetic_ecg(heart_rate=65, qt_ms=520, noise_level=0.01),
        expected_keywords= ["QTc"],
    )

    print(f"\n{'='*60}")
    print("  All tests complete!")
    print(f"{'='*60}")

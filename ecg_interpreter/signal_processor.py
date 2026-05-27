"""
ECG Signal Processor
====================
Phase 1: Read ECG signal and extract all clinically relevant parameters.

Supports:
  - CSV files  (time + voltage columns)
  - NumPy arrays (raw voltage samples)
  - PhysioNet WFDB files (if wfdb is installed)

Extracts:
  - R-peaks  → Heart Rate, RR intervals
  - P-waves  → PR interval
  - Q, S points → QRS duration
  - T-wave end   → QT / QTc interval
  - ST segment level → elevation / depression

Algorithm Overview:
  1. Bandpass filter  (0.5 – 40 Hz)  to remove baseline wander + high-freq noise
  2. Pan-Tompkins inspired R-peak detection using differentiation + squaring + MWI
  3. Fiducial point search around each R-peak for P, Q, S, T

Example:
    processor = ECGSignalProcessor(sampling_rate=500)
    params = processor.process_csv("ecg.csv", signal_col="lead_II")
    print(params.heart_rate)
    print(params.qrs_duration_ms)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
from scipy.signal import butter, filtfilt, find_peaks


# ──────────────────────────────────────────────────────────────────────────────
# Data containers
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ECGParameters:
    """
    All extracted parameters from a single ECG lead.
    Filled by ECGSignalProcessor — think of it as the measurement sheet.
    """

    # ── Raw signal info ───────────────────────────────────────────────────────
    sampling_rate: int = 500          # Hz
    duration_sec: float = 0.0         # total recording duration
    n_samples: int = 0

    # ── Rate & Rhythm ─────────────────────────────────────────────────────────
    heart_rate: float = 0.0           # bpm  (mean)
    heart_rate_min: float = 0.0       # bpm  (instantaneous min)
    heart_rate_max: float = 0.0       # bpm  (instantaneous max)
    rr_intervals_ms: list = field(default_factory=list)   # all RR intervals
    rr_mean_ms: float = 0.0
    rr_std_ms: float = 0.0            # high std → irregular rhythm
    r_peak_indices: list = field(default_factory=list)

    # ── Intervals (ms) ────────────────────────────────────────────────────────
    pr_interval_ms: float = 0.0       # normal: 120 – 200 ms
    qrs_duration_ms: float = 0.0      # normal: 60  – 100 ms
    qt_interval_ms: float = 0.0       # varies with rate
    qtc_ms: float = 0.0               # Bazett corrected: QT / √(RR in sec)

    # ── ST segment (mV) ───────────────────────────────────────────────────────
    # positive = elevation, negative = depression
    st_level_mv: float = 0.0          # mean ST level across all beats
    st_levels_per_beat: list = field(default_factory=list)

    # ── Fiducial points (sample indices, mean across beats) ───────────────────
    p_wave_indices: list = field(default_factory=list)
    q_point_indices: list = field(default_factory=list)
    s_point_indices: list = field(default_factory=list)
    t_wave_indices: list = field(default_factory=list)

    # ── Flags set during processing ───────────────────────────────────────────
    signal_quality: str = ""          # "good" / "poor" / "noisy"
    warnings: list = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────────
# Signal Processor
# ──────────────────────────────────────────────────────────────────────────────

class ECGSignalProcessor:
    """
    Reads and processes a raw ECG signal to extract clinical parameters.

    Parameters
    ----------
    sampling_rate : int
        Samples per second (Hz). Common values: 250, 360, 500, 1000.
    """

    def __init__(self, sampling_rate: int = 500):
        self.fs = sampling_rate

    # ── Public entry points ───────────────────────────────────────────────────

    def process_array(self, signal: np.ndarray) -> ECGParameters:
        """
        Process a raw 1D numpy array of voltage samples.

        Parameters
        ----------
        signal : np.ndarray
            Raw ECG voltage samples (mV or arbitrary units).

        Example
        -------
        import numpy as np
        signal = np.loadtxt("ecg_raw.txt")
        params = processor.process_array(signal)
        """
        return self._process(signal)

    def process_csv(
        self,
        filepath: str,
        signal_col: str = "signal",
        time_col: Optional[str] = None,
    ) -> ECGParameters:
        """
        Load ECG from a CSV file and process it.

        Expected CSV format (at minimum a voltage column):
            time,   signal
            0.000,  0.12
            0.002,  0.15
            ...

        Parameters
        ----------
        filepath   : path to CSV file
        signal_col : column name containing voltage values
        time_col   : optional time column (used to infer sampling rate if provided)

        Example
        -------
        params = processor.process_csv("ecg.csv", signal_col="lead_II")
        """
        df = pd.read_csv(filepath)

        if signal_col not in df.columns:
            raise ValueError(
                f"Column '{signal_col}' not found. Available columns: {list(df.columns)}"
            )

        # Infer sampling rate from time column if available
        if time_col and time_col in df.columns:
            dt = df[time_col].diff().median()
            if dt and dt > 0:
                self.fs = int(round(1.0 / dt))

        signal = df[signal_col].values.astype(float)
        return self._process(signal)

    def process_wfdb(self, record_path: str, channel: int = 0) -> ECGParameters:
        """
        Load a PhysioNet WFDB record.
        Requires: pip install wfdb

        Example
        -------
        # Download MIT-BIH record 100
        import wfdb
        wfdb.dl_database('mitdb', './data', records=['100'])
        params = processor.process_wfdb('./data/100', channel=0)
        """
        try:
            import wfdb
        except ImportError:
            raise ImportError("Install wfdb first:  pip install wfdb")

        record = wfdb.rdrecord(record_path)
        self.fs = record.fs
        signal = record.p_signal[:, channel]
        return self._process(signal)

    # ── Core processing pipeline ──────────────────────────────────────────────

    def _process(self, raw_signal: np.ndarray) -> ECGParameters:
        """
        Full pipeline:
          1. Filter signal
          2. Detect R-peaks
          3. Extract fiducial points (P, Q, S, T)
          4. Calculate all intervals
          5. Measure ST segment
        """
        params = ECGParameters(
            sampling_rate = self.fs,
            n_samples     = len(raw_signal),
            duration_sec  = len(raw_signal) / self.fs,
        )

        # Step 1 — Filter
        filtered = self._bandpass_filter(raw_signal)

        # Step 2 — Detect R-peaks
        r_peaks = self._detect_r_peaks(filtered)
        if len(r_peaks) < 2:
            params.warnings.append("Not enough R-peaks detected — check signal quality")
            params.signal_quality = "poor"
            return params

        params.r_peak_indices = r_peaks.tolist()

        # Step 3 — RR intervals & rate
        self._calc_rate_and_rr(params, r_peaks)

        # Step 4 — Fiducial points
        self._find_fiducial_points(params, filtered, r_peaks)

        # Step 5 — Intervals
        self._calc_intervals(params, filtered, r_peaks)

        # Step 6 — ST segment
        self._measure_st_segment(params, filtered, r_peaks)

        # Step 7 — Signal quality check
        self._assess_signal_quality(params, filtered)

        return params

    # ── Step 1: Bandpass filter ───────────────────────────────────────────────

    def _bandpass_filter(self, signal: np.ndarray) -> np.ndarray:
        """
        Apply a 4th-order Butterworth bandpass filter (0.5 – 40 Hz).

        0.5 Hz highpass → removes baseline wander (breathing artifact)
        40  Hz lowpass  → removes high-frequency noise & EMG artifact
        """
        nyq   = self.fs / 2
        low   = 0.5  / nyq
        high  = min(40.0 / nyq, 0.99)   # must be < 1
        b, a  = butter(4, [low, high], btype="band")
        return filtfilt(b, a, signal)

    # ── Step 2: R-peak detection ──────────────────────────────────────────────

    def _detect_r_peaks(self, signal: np.ndarray) -> np.ndarray:
        """
        Pan-Tompkins inspired R-peak detection:
          1. Differentiate  → amplifies steep QRS slopes
          2. Square         → makes all values positive, amplifies large slopes
          3. Moving window integration (MWI) → smooths & widens QRS
          4. find_peaks with adaptive threshold & minimum refractory period

        Refractory period = 200 ms (physiological minimum RR interval)
        """
        # Differentiate & square
        diff_signal    = np.diff(signal, prepend=signal[0])
        squared_signal = diff_signal ** 2

        # Moving window integration — window ~150 ms
        window = max(1, int(0.15 * self.fs))
        kernel = np.ones(window) / window
        mwi    = np.convolve(squared_signal, kernel, mode="same")

        # Adaptive threshold = 50% of signal max
        threshold = 0.5 * np.max(mwi)

        # Minimum distance between peaks = 200 ms refractory period
        min_distance = int(0.2 * self.fs)

        peaks, _ = find_peaks(mwi, height=threshold, distance=min_distance)
        return peaks

    # ── Step 3: Rate & RR intervals ───────────────────────────────────────────

    def _calc_rate_and_rr(self, params: ECGParameters, r_peaks: np.ndarray):
        """
        Calculate heart rate and RR interval statistics.

        RR interval (ms) = (samples between peaks / sampling_rate) × 1000
        Heart rate (bpm) = 60000 / RR (ms)
        """
        rr_samples = np.diff(r_peaks)
        rr_ms      = (rr_samples / self.fs) * 1000

        params.rr_intervals_ms = rr_ms.tolist()
        params.rr_mean_ms      = float(np.mean(rr_ms))
        params.rr_std_ms       = float(np.std(rr_ms))

        hr_per_beat            = 60000 / rr_ms
        params.heart_rate      = float(np.mean(hr_per_beat))
        params.heart_rate_min  = float(np.min(hr_per_beat))
        params.heart_rate_max  = float(np.max(hr_per_beat))

    # ── Step 4: Fiducial point detection ─────────────────────────────────────

    def _find_fiducial_points(
        self, params: ECGParameters, signal: np.ndarray, r_peaks: np.ndarray
    ):
        """
        For each R-peak, search in fixed windows to find P, Q, S, T.

        Search windows (relative to R-peak):
          Q : 20–60 ms BEFORE R  (first minimum before R)
          S : 20–80 ms AFTER  R  (first minimum after R)
          P : 80–200 ms BEFORE R (peak in PR segment)
          T : 100–400 ms AFTER R (peak after S-wave)
        """
        q_pts, s_pts, p_pts, t_pts = [], [], [], []

        for r in r_peaks:
            # ── Q point: minimum 20–60 ms before R ──
            q_start = max(0, r - int(0.06 * self.fs))
            q_end   = max(0, r - int(0.02 * self.fs))
            if q_start < q_end:
                q = q_start + np.argmin(signal[q_start:q_end])
                q_pts.append(int(q))

            # ── S point: minimum 20–80 ms after R ──
            s_start = r + int(0.02 * self.fs)
            s_end   = min(len(signal), r + int(0.08 * self.fs))
            if s_start < s_end:
                s = s_start + np.argmin(signal[s_start:s_end])
                s_pts.append(int(s))

            # ── P wave: peak 80–200 ms before R ──
            p_start = max(0, r - int(0.20 * self.fs))
            p_end   = max(0, r - int(0.08 * self.fs))
            if p_start < p_end:
                p = p_start + np.argmax(signal[p_start:p_end])
                p_pts.append(int(p))

            # ── T wave: peak 100–400 ms after R ──
            t_start = min(len(signal) - 1, r + int(0.10 * self.fs))
            t_end   = min(len(signal),     r + int(0.40 * self.fs))
            if t_start < t_end:
                t = t_start + np.argmax(signal[t_start:t_end])
                t_pts.append(int(t))

        params.q_point_indices = q_pts
        params.s_point_indices = s_pts
        params.p_wave_indices  = p_pts
        params.t_wave_indices  = t_pts

    # ── Step 5: Calculate intervals ───────────────────────────────────────────

    def _calc_intervals(
        self, params: ECGParameters, signal: np.ndarray, r_peaks: np.ndarray
    ):
        """
        Calculate PR, QRS, QT, and QTc intervals.

        PR  interval = P-wave onset to R-peak   (normal: 120–200 ms)
        QRS duration = Q-point to S-point       (normal: 60–100 ms)
        QT  interval = Q-point to T-wave end    (normal: 350–440 ms)
        QTc (Bazett) = QT / √(RR in seconds)   (normal: < 440 ms men, < 460 ms women)
        """

        # QRS duration: S - Q  (in samples → ms)
        if params.q_point_indices and params.s_point_indices:
            n = min(len(params.q_point_indices), len(params.s_point_indices))
            qrs_durations = [
                (params.s_point_indices[i] - params.q_point_indices[i]) / self.fs * 1000
                for i in range(n)
                if params.s_point_indices[i] > params.q_point_indices[i]
            ]
            if qrs_durations:
                params.qrs_duration_ms = float(np.median(qrs_durations))

        # PR interval: P-wave peak to R-peak
        if params.p_wave_indices:
            n = min(len(params.p_wave_indices), len(r_peaks))
            pr_intervals = [
                (r_peaks[i] - params.p_wave_indices[i]) / self.fs * 1000
                for i in range(n)
                if r_peaks[i] > params.p_wave_indices[i]
            ]
            if pr_intervals:
                params.pr_interval_ms = float(np.median(pr_intervals))

        # QT interval: Q to T-wave
        if params.q_point_indices and params.t_wave_indices:
            n = min(len(params.q_point_indices), len(params.t_wave_indices))
            qt_intervals = [
                (params.t_wave_indices[i] - params.q_point_indices[i]) / self.fs * 1000
                for i in range(n)
                if params.t_wave_indices[i] > params.q_point_indices[i]
            ]
            if qt_intervals:
                params.qt_interval_ms = float(np.median(qt_intervals))

                # QTc — Bazett formula: QTc = QT / √(RR in seconds)
                # Example: QT=380ms, RR=800ms → QTc = 380/√0.8 = 425ms
                if params.rr_mean_ms > 0:
                    rr_sec = params.rr_mean_ms / 1000
                    params.qtc_ms = params.qt_interval_ms / np.sqrt(rr_sec)

    # ── Step 6: ST segment ────────────────────────────────────────────────────

    def _measure_st_segment(
        self, params: ECGParameters, signal: np.ndarray, r_peaks: np.ndarray
    ):
        """
        Measure ST segment level for each beat.

        ST is measured at the J-point + 60ms (standard clinical method).
        J-point ≈ S-point (end of QRS).
        Baseline reference = PR segment (isoelectric line).

        ST elevation > +0.1 mV → STEMI suspect
        ST depression < -0.1 mV → Ischemia / NSTEMI suspect
        """
        st_levels = []

        for i, r in enumerate(r_peaks):
            # J-point: 60 ms after S-point (or after R if S not found)
            if i < len(params.s_point_indices):
                j_point = params.s_point_indices[i] + int(0.06 * self.fs)
            else:
                j_point = r + int(0.08 * self.fs)

            # Baseline: PR segment (40ms before R)
            pr_start = max(0, r - int(0.04 * self.fs))
            pr_end   = max(0, r - int(0.01 * self.fs))

            if j_point < len(signal) and pr_start < pr_end:
                st_value   = float(signal[j_point])
                baseline   = float(np.mean(signal[pr_start:pr_end]))
                st_levels.append(st_value - baseline)

        if st_levels:
            params.st_levels_per_beat = st_levels
            params.st_level_mv        = float(np.mean(st_levels))

    # ── Step 7: Signal quality ────────────────────────────────────────────────

    def _assess_signal_quality(self, params: ECGParameters, signal: np.ndarray):
        """
        Simple quality check based on:
          - RR interval variability (high std → noisy peaks)
          - Expected vs detected beat count
        """
        expected_beats = int(params.duration_sec / 60 * 60)  # rough estimate at 60bpm
        detected_beats = len(params.r_peak_indices)

        if params.rr_std_ms > 150:
            params.signal_quality = "noisy"
            params.warnings.append(
                f"High RR variability (std={params.rr_std_ms:.0f}ms) — signal may be noisy"
            )
        elif detected_beats < 3:
            params.signal_quality = "poor"
            params.warnings.append("Very few beats detected — check signal and sampling rate")
        else:
            params.signal_quality = "good"

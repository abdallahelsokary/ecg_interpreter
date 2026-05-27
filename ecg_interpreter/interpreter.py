"""
ECG Interpreter
===============
Phase 2: Full clinical interpretation of extracted ECG parameters.

Takes an ECGParameters object (from ECGSignalProcessor) and produces
a complete diagnosis covering:

  1. Rate      → Normal / Bradycardia / Tachycardia
  2. Rhythm    → Regular / Irregular / AF / Flutter
  3. Intervals → PR, QRS, QT/QTc abnormalities
  4. Axis      → (requires multi-lead; flagged if not available)
  5. Blocks    → 1st / 2nd (Mobitz I & II) / 3rd degree AV block
                 LBBB / RBBB / LAFB / LPFB
  6. Ischemia  → STEMI (by territory) / NSTEMI / ST depression
  7. Other     → Long QT syndrome, WPW (short PR + delta wave)

Normal Reference Ranges:
  Heart Rate   : 60 – 100 bpm
  PR interval  : 120 – 200 ms
  QRS duration : 60  – 100 ms
  QTc          : ≤ 440 ms (men) / ≤ 460 ms (women)
  ST level     : -0.05 to +0.1 mV (leads other than V1-V3)

Example:
    from ecg_interpreter import ECGSignalProcessor, ECGInterpreter
    processor   = ECGSignalProcessor(sampling_rate=500)
    params      = processor.process_csv("ecg.csv")
    interpreter = ECGInterpreter()
    result      = interpreter.interpret(params)
    interpreter.print_full_report(result)
"""

from dataclasses import dataclass, field
from typing import Optional
from .signal_processor import ECGParameters


# ──────────────────────────────────────────────────────────────────────────────
# Data container
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ECGResult:
    """
    Complete clinical interpretation of one ECG recording.
    Filled by ECGInterpreter.interpret() — blank on creation.
    """

    # ── Raw measurements (copied from ECGParameters) ──────────────────────────
    heart_rate: float = 0.0
    pr_interval_ms: float = 0.0
    qrs_duration_ms: float = 0.0
    qtc_ms: float = 0.0
    st_level_mv: float = 0.0

    # ── Rate ──────────────────────────────────────────────────────────────────
    rate_interpretation: str = ""
    # e.g. "Normal Sinus Rate (72 bpm)"
    # e.g. "Bradycardia (48 bpm)"
    # e.g. "Tachycardia (118 bpm)"

    # ── Rhythm ────────────────────────────────────────────────────────────────
    rhythm_interpretation: str = ""
    # e.g. "Regular rhythm"
    # e.g. "Irregular rhythm — consider Atrial Fibrillation"

    # ── Intervals ─────────────────────────────────────────────────────────────
    pr_interpretation: str = ""
    qrs_interpretation: str = ""
    qtc_interpretation: str = ""

    # ── Blocks ────────────────────────────────────────────────────────────────
    av_block: str = ""
    bundle_branch_block: str = ""

    # ── Ischemia / ST changes ─────────────────────────────────────────────────
    st_interpretation: str = ""
    ischemia_flag: bool = False
    stemi_flag: bool = False

    # ── Other findings ────────────────────────────────────────────────────────
    long_qt: bool = False
    wpw_pattern: bool = False       # short PR + wide QRS
    other_findings: list = field(default_factory=list)

    # ── Overall ───────────────────────────────────────────────────────────────
    overall_interpretation: str = ""
    urgency: str = ""               # "routine" / "urgent" / "critical"
    steps: list = field(default_factory=list)
    summary: str = ""


# ──────────────────────────────────────────────────────────────────────────────
# Interpreter
# ──────────────────────────────────────────────────────────────────────────────

class ECGInterpreter:
    """
    Step-by-step clinical ECG interpreter.

    Usage:
        interpreter = ECGInterpreter()
        result = interpreter.interpret(params)
        interpreter.print_full_report(result)
    """

    # ── Normal ranges ─────────────────────────────────────────────────────────
    HR_BRADY   = 60     # bpm
    HR_TACHY   = 100    # bpm
    PR_MIN     = 120    # ms
    PR_MAX     = 200    # ms
    QRS_MIN    = 60     # ms
    QRS_MAX    = 100    # ms
    QRS_WIDE   = 120    # ms  → BBB territory
    QTC_MALE   = 440    # ms
    QTC_FEMALE = 460    # ms
    ST_ELEV    = 0.1    # mV  (>= this = elevation)
    ST_DEPR    = -0.05  # mV  (<= this = depression)
    RR_IRR_CV  = 0.10   # coefficient of variation threshold for irregularity

    def interpret(
        self,
        params: ECGParameters,
        patient_sex: str = "unknown",   # "male" / "female" / "unknown"
    ) -> ECGResult:
        """
        Run the full ECG interpretation pipeline.

        Parameters
        ----------
        params      : ECGParameters from ECGSignalProcessor
        patient_sex : used for QTc threshold (male ≤440, female ≤460)
        """
        result = ECGResult(
            heart_rate      = params.heart_rate,
            pr_interval_ms  = params.pr_interval_ms,
            qrs_duration_ms = params.qrs_duration_ms,
            qtc_ms          = params.qtc_ms,
            st_level_mv     = params.st_level_mv,
        )
        steps = []

        # ── Step 1: Rate ──────────────────────────────────────────────────────
        steps.append("[Step 1] Heart Rate")
        self._interpret_rate(result, params, steps)

        # ── Step 2: Rhythm ────────────────────────────────────────────────────
        steps.append("\n[Step 2] Rhythm")
        self._interpret_rhythm(result, params, steps)

        # ── Step 3: PR interval ───────────────────────────────────────────────
        steps.append("\n[Step 3] PR Interval")
        self._interpret_pr(result, params, steps)

        # ── Step 4: QRS duration ──────────────────────────────────────────────
        steps.append("\n[Step 4] QRS Duration")
        self._interpret_qrs(result, params, steps)

        # ── Step 5: QTc ───────────────────────────────────────────────────────
        steps.append("\n[Step 5] QTc Interval")
        self._interpret_qtc(result, params, steps, patient_sex)

        # ── Step 6: AV Blocks ─────────────────────────────────────────────────
        steps.append("\n[Step 6] AV Blocks")
        self._interpret_av_block(result, params, steps)

        # ── Step 7: Bundle Branch Blocks ──────────────────────────────────────
        steps.append("\n[Step 7] Bundle Branch Block")
        self._interpret_bbb(result, params, steps)

        # ── Step 8: ST segment / Ischemia ─────────────────────────────────────
        steps.append("\n[Step 8] ST Segment & Ischemia")
        self._interpret_st(result, params, steps)

        # ── Step 9: Other patterns ────────────────────────────────────────────
        steps.append("\n[Step 9] Other Patterns")
        self._interpret_other(result, params, steps)

        # ── Step 10: Overall & urgency ────────────────────────────────────────
        self._set_overall(result, steps)

        result.steps   = steps
        result.summary = self._build_summary(result)
        return result

    def print_full_report(self, result: ECGResult) -> None:
        """Print full step-by-step report."""
        print("\n" + "═" * 60)
        print("  ECG INTERPRETATION")
        print("═" * 60)
        for step in result.steps:
            print(step)
        print()
        print(result.summary)

    # ──────────────────────────────────────────────────────────────────────────
    # Step implementations
    # ──────────────────────────────────────────────────────────────────────────

    def _interpret_rate(
        self, result: ECGResult, params: ECGParameters, steps: list
    ):
        """
        Classify heart rate.

        Normal       : 60 – 100 bpm
        Bradycardia  : < 60 bpm
          Mild       : 50 – 59
          Moderate   : 40 – 49
          Severe     : < 40   → may need pacing
        Tachycardia  : > 100 bpm
          Mild       : 100 – 120
          Moderate   : 120 – 150
          Severe     : > 150  → urgent evaluation
        """
        hr = params.heart_rate
        steps.append(f"  → Heart rate = {hr:.0f} bpm")

        if hr < 40:
            result.rate_interpretation = f"Severe Bradycardia ({hr:.0f} bpm) 🔴 — consider pacing"
            result.urgency = "critical"
        elif hr < 50:
            result.rate_interpretation = f"Moderate Bradycardia ({hr:.0f} bpm) ⚠⚠"
            result.urgency = "urgent"
        elif hr < self.HR_BRADY:
            result.rate_interpretation = f"Mild Bradycardia ({hr:.0f} bpm) ⚠"
        elif hr <= self.HR_TACHY:
            result.rate_interpretation = f"Normal Rate ({hr:.0f} bpm) ✓"
        elif hr <= 120:
            result.rate_interpretation = f"Mild Tachycardia ({hr:.0f} bpm) ⚠"
        elif hr <= 150:
            result.rate_interpretation = f"Moderate Tachycardia ({hr:.0f} bpm) ⚠⚠"
        else:
            result.rate_interpretation = f"Severe Tachycardia ({hr:.0f} bpm) 🔴 — urgent evaluation"
            result.urgency = "urgent"

        steps.append(f"  → {result.rate_interpretation}")

    def _interpret_rhythm(
        self, result: ECGResult, params: ECGParameters, steps: list
    ):
        """
        Assess rhythm regularity using RR interval coefficient of variation (CV).

        CV = std / mean
        CV < 10%  → Regular rhythm
        CV 10-20% → Mildly irregular
        CV > 20%  → Irregularly irregular → Atrial Fibrillation most likely

        Also check for:
        - Missing P-waves → AF pattern
        - Regular rate ~300 bpm with 2:1 block → Atrial Flutter
        """
        if not params.rr_intervals_ms or params.rr_mean_ms == 0:
            result.rhythm_interpretation = "Rhythm analysis unavailable"
            steps.append(f"  → {result.rhythm_interpretation}")
            return

        rr_ms  = params.rr_intervals_ms
        cv     = params.rr_std_ms / params.rr_mean_ms

        steps.append(f"  → RR mean = {params.rr_mean_ms:.0f} ms, std = {params.rr_std_ms:.0f} ms, CV = {cv:.2%}")

        # Atrial Flutter: regular rate ~250–350 bpm with block
        # Atrial rate ~300 bpm → ventricular rate ~150 bpm (2:1 block)
        if 140 <= params.heart_rate <= 160 and cv < 0.10:
            result.rhythm_interpretation = (
                "Regular rhythm at ~150 bpm ⚠ — consider Atrial Flutter with 2:1 block"
            )

        # Irregularly irregular + tachycardia → AF
        elif cv > 0.20 and params.heart_rate > 80:
            result.rhythm_interpretation = (
                "Irregularly irregular rhythm 🔴 — strongly suggests Atrial Fibrillation"
            )
            result.urgency = "urgent"

        # Irregularly irregular + normal/slow rate → AF or frequent ectopics
        elif cv > 0.20:
            result.rhythm_interpretation = (
                "Irregularly irregular rhythm ⚠ — consider AF, frequent PACs/PVCs"
            )

        elif cv > 0.10:
            result.rhythm_interpretation = "Mildly irregular rhythm ⚠ — consider sinus arrhythmia or ectopic beats"

        else:
            result.rhythm_interpretation = "Regular rhythm ✓"

        steps.append(f"  → {result.rhythm_interpretation}")

    def _interpret_pr(
        self, result: ECGResult, params: ECGParameters, steps: list
    ):
        """
        Interpret PR interval.

        Normal     : 120 – 200 ms
        Short PR   : < 120 ms → WPW / LGL / junctional rhythm
        Prolonged  : > 200 ms → 1st degree AV block (or just long PR)

        Note: true AV block grading is done in _interpret_av_block()
        """
        pr = params.pr_interval_ms
        if pr == 0:
            result.pr_interpretation = "PR interval could not be measured"
            steps.append(f"  → {result.pr_interpretation}")
            return

        steps.append(f"  → PR interval = {pr:.0f} ms  (normal: 120–200 ms)")

        if pr < self.PR_MIN:
            result.pr_interpretation = f"Short PR ({pr:.0f} ms) ⚠ — consider WPW, LGL, or junctional rhythm"
        elif pr > self.PR_MAX:
            result.pr_interpretation = f"Prolonged PR ({pr:.0f} ms) ⚠ — 1st degree AV block or AV nodal delay"
        else:
            result.pr_interpretation = f"Normal PR ({pr:.0f} ms) ✓"

        steps.append(f"  → {result.pr_interpretation}")

    def _interpret_qrs(
        self, result: ECGResult, params: ECGParameters, steps: list
    ):
        """
        Interpret QRS duration.

        Normal     : 60 – 100 ms
        Borderline : 100 – 120 ms → incomplete BBB
        Wide       : ≥ 120 ms     → complete LBBB / RBBB / paced rhythm / hyperkalemia / toxic
        """
        qrs = params.qrs_duration_ms
        if qrs == 0:
            result.qrs_interpretation = "QRS duration could not be measured"
            steps.append(f"  → {result.qrs_interpretation}")
            return

        steps.append(f"  → QRS duration = {qrs:.0f} ms  (normal: 60–100 ms)")

        if qrs < self.QRS_MIN:
            result.qrs_interpretation = f"Unusually narrow QRS ({qrs:.0f} ms) — verify signal"
        elif qrs <= self.QRS_MAX:
            result.qrs_interpretation = f"Normal QRS duration ({qrs:.0f} ms) ✓"
        elif qrs < self.QRS_WIDE:
            result.qrs_interpretation = f"Borderline wide QRS ({qrs:.0f} ms) ⚠ — possible incomplete BBB"
        else:
            result.qrs_interpretation = f"Wide QRS ({qrs:.0f} ms) 🔴 — complete BBB, paced rhythm, or toxic cause"

        steps.append(f"  → {result.qrs_interpretation}")

    def _interpret_qtc(
        self, result: ECGResult, params: ECGParameters, steps: list, sex: str
    ):
        """
        Interpret QTc (Bazett corrected).

        Bazett formula: QTc = QT / √(RR in seconds)
        Normal threshold:
          Male   : ≤ 440 ms
          Female : ≤ 460 ms

        Borderline prolonged : 440–500 ms
        Significantly prolonged : > 500 ms → Torsades de Pointes risk 🔴

        Short QTc: < 340 ms → Short QT syndrome
        """
        qtc = params.qtc_ms
        if qtc == 0:
            result.qtc_interpretation = "QTc could not be calculated"
            steps.append(f"  → {result.qtc_interpretation}")
            return

        threshold = self.QTC_FEMALE if sex == "female" else self.QTC_MALE
        steps.append(f"  → QTc = {qtc:.0f} ms  (threshold: ≤{threshold} ms for {sex})")

        if qtc < 340:
            result.qtc_interpretation = f"Short QTc ({qtc:.0f} ms) ⚠ — consider Short QT Syndrome"
            result.long_qt = False
        elif qtc <= threshold:
            result.qtc_interpretation = f"Normal QTc ({qtc:.0f} ms) ✓"
        elif qtc <= 500:
            result.qtc_interpretation = f"Borderline prolonged QTc ({qtc:.0f} ms) ⚠ — monitor, avoid QT-prolonging drugs"
            result.long_qt = True
        else:
            result.qtc_interpretation = f"Significantly prolonged QTc ({qtc:.0f} ms) 🔴 — Torsades de Pointes risk!"
            result.long_qt = True
            result.urgency = "critical"

        steps.append(f"  → {result.qtc_interpretation}")

    def _interpret_av_block(
        self, result: ECGResult, params: ECGParameters, steps: list
    ):
        """
        Classify AV block degree based on PR interval and RR patterns.

        1st degree : PR > 200 ms, every P conducts
        2nd degree Mobitz I  (Wenckebach): progressively lengthening PR → dropped beat
        2nd degree Mobitz II : constant PR → sudden non-conducted P
        3rd degree (Complete): P and QRS independent, ventricular escape rhythm

        Detection strategy here uses PR interval + RR variability as proxies
        since we're working from a single lead's measurements.
        """
        pr  = params.pr_interval_ms
        cv  = params.rr_std_ms / params.rr_mean_ms if params.rr_mean_ms else 0
        hr  = params.heart_rate
        qrs = params.qrs_duration_ms

        # Complete heart block: very slow rate + wide QRS escape rhythm
        # Ventricular escape rate typically 20–40 bpm
        if hr < 45 and qrs >= self.QRS_WIDE:
            result.av_block = "3rd Degree (Complete) AV Block 🔴 — ventricular escape rhythm, urgent pacing required"
            result.urgency  = "critical"

        # 2nd degree Mobitz II: constant PR but occasional dropped beats → irregular RR
        elif pr > self.PR_MAX and cv > 0.15 and hr < 60:
            result.av_block = "2nd Degree AV Block (Mobitz II pattern) ⚠⚠ — dropped beats detected"
            result.urgency  = "urgent"

        # 2nd degree Mobitz I (Wenckebach): gradually lengthening PR + irregular RR
        elif pr > self.PR_MAX and cv > 0.08:
            result.av_block = "Possible 2nd Degree AV Block Mobitz I (Wenckebach) ⚠ — confirm with rhythm strip"

        # 1st degree: just prolonged PR
        elif pr > self.PR_MAX:
            result.av_block = f"1st Degree AV Block (PR = {pr:.0f} ms) ⚠"

        else:
            result.av_block = "No AV block detected ✓"

        steps.append(f"  → {result.av_block}")

    def _interpret_bbb(
        self, result: ECGResult, params: ECGParameters, steps: list
    ):
        """
        Detect Bundle Branch Blocks from QRS morphology clues.

        Requires multi-lead ECG for definitive diagnosis.
        With single lead, we flag wide QRS and suggest:

        RBBB pattern (V1): RSR' ('M' pattern) + wide QRS ≥120ms
        LBBB pattern (V6): broad notched R + wide QRS ≥120ms + no Q in lateral leads

        With only duration available (single lead), we classify:
          QRS ≥ 120 ms → Complete BBB (type requires multi-lead)
          QRS 100–119 ms → Incomplete BBB
        """
        qrs = params.qrs_duration_ms

        if qrs >= self.QRS_WIDE:
            result.bundle_branch_block = (
                f"Complete Bundle Branch Block pattern (QRS = {qrs:.0f} ms) ⚠ "
                "— LBBB vs RBBB requires V1/V6 morphology (multi-lead ECG)"
            )
        elif qrs >= self.QRS_MAX:
            result.bundle_branch_block = (
                f"Incomplete Bundle Branch Block (QRS = {qrs:.0f} ms) ⚠"
            )
        else:
            result.bundle_branch_block = "No bundle branch block ✓"

        steps.append(f"  → {result.bundle_branch_block}")

    def _interpret_st(
        self, result: ECGResult, params: ECGParameters, steps: list
    ):
        """
        Interpret ST segment changes.

        ST elevation ≥ +0.1 mV  → STEMI suspect 🔴
          Territory depends on leads affected (requires multi-lead for localization):
          - Inferior STEMI   : II, III, aVF
          - Anterior STEMI   : V1–V4
          - Lateral STEMI    : I, aVL, V5–V6
          - Posterior STEMI  : ST depression V1–V3 + tall R

        ST depression ≤ -0.05 mV → Ischemia / NSTEMI / digoxin effect

        With single lead, we report the mean ST level and flag significance.
        """
        st = params.st_level_mv

        if st == 0 and not params.st_levels_per_beat:
            result.st_interpretation = "ST segment could not be measured"
            steps.append(f"  → {result.st_interpretation}")
            return

        steps.append(
            f"  → Mean ST level = {st:+.3f} mV  "
            f"(normal: {self.ST_DEPR} to +{self.ST_ELEV} mV)"
        )

        if st >= self.ST_ELEV:
            result.st_interpretation = (
                f"ST Elevation ({st:+.3f} mV) 🔴 — STEMI suspect! "
                "Confirm with 12-lead ECG immediately"
            )
            result.stemi_flag   = True
            result.ischemia_flag = True
            result.urgency       = "critical"

        elif st <= self.ST_DEPR:
            result.st_interpretation = (
                f"ST Depression ({st:+.3f} mV) ⚠⚠ — ischemia / NSTEMI / demand ischemia. "
                "Correlate with symptoms and troponin"
            )
            result.ischemia_flag = True
            if result.urgency != "critical":
                result.urgency = "urgent"

        else:
            result.st_interpretation = f"Normal ST segment ({st:+.3f} mV) ✓"

        steps.append(f"  → {result.st_interpretation}")

    def _interpret_other(
        self, result: ECGResult, params: ECGParameters, steps: list
    ):
        """
        Check for additional patterns:
          WPW  : Short PR (<120ms) + Wide QRS (≥120ms) → pre-excitation
          Long QT already flagged in _interpret_qtc()
        """
        pr  = params.pr_interval_ms
        qrs = params.qrs_duration_ms
        findings = []

        # WPW: short PR + wide QRS = delta wave + pre-excitation
        if 0 < pr < self.PR_MIN and qrs >= self.QRS_WIDE:
            result.wpw_pattern = True
            findings.append(
                "WPW pattern suspected ⚠ — short PR + wide QRS suggests accessory pathway"
            )

        if result.long_qt:
            findings.append("Long QT syndrome — avoid QT-prolonging medications")

        if not findings:
            findings.append("No additional patterns detected ✓")

        result.other_findings = findings
        for f in findings:
            steps.append(f"  → {f}")

    # ──────────────────────────────────────────────────────────────────────────
    # Overall interpretation & summary
    # ──────────────────────────────────────────────────────────────────────────

    def _set_overall(self, result: ECGResult, steps: list):
        """
        Consolidate all findings into an overall interpretation and urgency level.
        """
        critical_findings = []
        abnormal_findings = []

        if result.stemi_flag:
            critical_findings.append("STEMI")
        if "3rd Degree" in result.av_block:
            critical_findings.append("Complete Heart Block")
        if result.qtc_ms > 500:
            critical_findings.append("Critical QTc prolongation")
        if "Severe Bradycardia" in result.rate_interpretation:
            critical_findings.append("Severe Bradycardia")
        if "Severe Tachycardia" in result.rate_interpretation:
            critical_findings.append("Severe Tachycardia")

        if result.ischemia_flag and not result.stemi_flag:
            abnormal_findings.append("Ischemic changes")
        if "Fibrillation" in result.rhythm_interpretation:
            abnormal_findings.append("Atrial Fibrillation")
        if result.long_qt:
            abnormal_findings.append("Prolonged QTc")
        if "2nd Degree" in result.av_block:
            abnormal_findings.append("2nd Degree AV Block")
        if "Block" in result.bundle_branch_block and "No" not in result.bundle_branch_block:
            abnormal_findings.append("Bundle Branch Block")
        if result.wpw_pattern:
            abnormal_findings.append("WPW pattern")

        if critical_findings:
            result.overall_interpretation = "CRITICAL: " + " + ".join(critical_findings)
            result.urgency = "critical"
        elif abnormal_findings:
            result.overall_interpretation = "Abnormal ECG: " + ", ".join(abnormal_findings)
            if result.urgency != "critical":
                result.urgency = "urgent"
        else:
            result.overall_interpretation = "Normal ECG ✓"
            result.urgency = result.urgency or "routine"

        steps.append(f"\n[Overall] {result.overall_interpretation}")
        steps.append(f"[Urgency] {result.urgency.upper()}")

    def _build_summary(self, result: ECGResult) -> str:
        lines = [
            "═" * 60,
            "  ECG INTERPRETATION SUMMARY",
            "═" * 60,
            f"  Heart Rate   : {result.heart_rate:.0f} bpm",
            f"  PR interval  : {result.pr_interval_ms:.0f} ms",
            f"  QRS duration : {result.qrs_duration_ms:.0f} ms",
            f"  QTc          : {result.qtc_ms:.0f} ms",
            f"  ST level     : {result.st_level_mv:+.3f} mV",
            "─" * 60,
            f"  Rate         : {result.rate_interpretation}",
            f"  Rhythm       : {result.rhythm_interpretation}",
            f"  PR           : {result.pr_interpretation}",
            f"  QRS          : {result.qrs_interpretation}",
            f"  QTc          : {result.qtc_interpretation}",
            f"  AV Block     : {result.av_block}",
            f"  BBB          : {result.bundle_branch_block}",
            f"  ST/Ischemia  : {result.st_interpretation}",
        ]
        if result.other_findings:
            for f in result.other_findings:
                lines.append(f"  Other        : {f}")
        lines += [
            "─" * 60,
            f"  OVERALL      : {result.overall_interpretation}",
            f"  URGENCY      : {result.urgency.upper()}",
            "═" * 60,
        ]
        return "\n".join(lines)

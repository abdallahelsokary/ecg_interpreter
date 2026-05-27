"""
ecg-interpreter
===============
A Python library for step-by-step clinical ECG interpretation.

Quick start:
    from ecg_interpreter import ECGSignalProcessor, ECGInterpreter

    processor   = ECGSignalProcessor(sampling_rate=500)
    params      = processor.process_csv("ecg.csv", signal_col="lead_II")

    interpreter = ECGInterpreter()
    result      = interpreter.interpret(params, patient_sex="male")
    interpreter.print_full_report(result)
"""

from .signal_processor import ECGSignalProcessor, ECGParameters
from .interpreter import ECGInterpreter, ECGResult

__all__ = [
    "ECGSignalProcessor",
    "ECGParameters",
    "ECGInterpreter",
    "ECGResult",
]

__version__ = "0.1.0"

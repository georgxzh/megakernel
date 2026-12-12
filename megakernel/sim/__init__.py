"""Pure-Python simulator of the megakernel interpreter, scheduler output and counter sync.

Standard library only. This is the part of the project that can be tested without a GPU.
"""

from .checker import CheckError, CoverageError, RaceError
from .engine import (STRATEGIES, DeadlockError, InterleaveResult, Machine, Program, TimedResult,
                     run_interleaved, run_session, run_timed)
from .report import chrome_trace, per_worker_table, summary
from .semantics import Access, Mode, SemanticError, accesses

__all__ = [
    "CheckError", "CoverageError", "RaceError", "DeadlockError", "SemanticError", "STRATEGIES",
    "InterleaveResult", "Machine", "Program", "TimedResult", "run_interleaved", "run_session", "run_timed",
    "chrome_trace", "per_worker_table", "summary", "Access", "Mode", "accesses",
]

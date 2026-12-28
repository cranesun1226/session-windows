from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd


@dataclass(frozen=True, slots=True)
class WalkForwardSplit:
    train_start: date
    train_end: date
    test_start: date
    test_end: date

    def __post_init__(self) -> None:
        if not self.train_start < self.train_end <= self.test_start < self.test_end:
            raise ValueError("walk-forward ranges must be ordered, causal half-open intervals")


def walk_forward_splits(
    sessions: pd.DatetimeIndex,
    *,
    train_sessions: int,
    test_sessions: int,
    step_sessions: int | None = None,
    embargo_sessions: int = 0,
) -> list[WalkForwardSplit]:
    index = pd.DatetimeIndex(sessions)
    lengths = (train_sessions, test_sessions, embargo_sessions)
    if step_sessions is not None:
        lengths += (step_sessions,)
    if any(type(length) is not int for length in lengths):
        raise ValueError("session counts must be integers")
    if index.hasnans:
        raise ValueError("sessions cannot contain missing dates")
    if index.tz is not None or not index.equals(index.normalize()):
        raise ValueError("sessions must be timezone-naive normalized dates")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("sessions must be unique and sorted")
    if train_sessions <= 0 or test_sessions <= 0:
        raise ValueError("train_sessions and test_sessions must be positive")
    if embargo_sessions < 0:
        raise ValueError("embargo_sessions must be non-negative")
    step = test_sessions if step_sessions is None else step_sessions
    if step <= 0:
        raise ValueError("step_sessions must be positive")

    splits = []
    test_start_position = train_sessions + embargo_sessions
    while test_start_position + test_sessions <= len(index):
        train_end_position = test_start_position - embargo_sessions
        train = index[train_end_position - train_sessions : train_end_position]
        test = index[test_start_position : test_start_position + test_sessions]
        splits.append(
            WalkForwardSplit(
                train_start=train[0].date(),
                train_end=train[-1].date() + timedelta(days=1),
                test_start=test[0].date(),
                test_end=test[-1].date() + timedelta(days=1),
            )
        )
        test_start_position += step
    return splits

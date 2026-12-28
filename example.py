import pandas as pd
from windows import walk_forward_splits

days = pd.date_range("2030-01-01", periods=7)
parts = walk_forward_splits(days, train_sessions=3, test_sessions=2, embargo_sessions=1)
assert len(parts) == 1
assert parts[0].train_end.isoformat() == "2030-01-04"
assert parts[0].test_start.isoformat() == "2030-01-05"
assert parts[0].test_end.isoformat() == "2030-01-07"
print(parts[0])


def split(index, **options):
    return walk_forward_splits(index, train_sessions=2, test_sessions=2, **options)


gaps = pd.to_datetime(["2030-01-01", "2030-01-02", "2030-02-14", "2030-02-15"])
assert (split(gaps)[0].test_start - split(gaps)[0].train_end).days == 42
assert len(split(days, step_sessions=1)) == 4
assert len(split(days)) == 2
assert split(days[:3]) == []

for bad in [days[::-1], days[[0, 0]], days.tz_localize("UTC"),
            days + pd.Timedelta(hours=1), pd.DatetimeIndex([pd.NaT])]:
    try:
        split(bad)
    except ValueError:
        continue
    raise AssertionError("Invalid observation dates were accepted")

for options in [{"step_sessions": 0}, {"embargo_sessions": -1}, {"step_sessions": 1.5}]:
    try:
        split(days, **options)
    except ValueError:
        continue
    raise AssertionError("Invalid window length was accepted")

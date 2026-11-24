import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import xarray as xr
from numpy.testing import assert_array_equal

import qnt.filter as qnfilter

pytestmark = pytest.mark.usefixtures("quiet_tracking")

DAYS = pd.date_range("2024-01-01", periods=5, freq="D")
ASSETS = ["a", "b", "c", "d", "e"]


def make_data(times: pd.DatetimeIndex = DAYS, assets: list[str] = ASSETS) -> xr.DataArray:
    return xr.DataArray(
        np.ones((1, len(times), len(assets))),
        dims=["field", "time", "asset"],
        coords={"field": ["close"], "time": times, "asset": assets},
    )


def make_ranks(times: pd.DatetimeIndex = DAYS, assets: list[str] = ASSETS) -> xr.DataArray:
    return xr.DataArray(
        np.zeros((len(times), len(assets))),
        dims=["time", "asset"],
        coords={"time": times, "asset": assets},
    )


def criterion_of(
    rows: npt.ArrayLike, times: pd.DatetimeIndex | None = None, assets: list[str] | None = None
) -> xr.DataArray:
    values = np.asarray(rows, dtype=np.float64)
    return xr.DataArray(
        values,
        dims=["time", "asset"],
        coords={
            "time": times if times is not None else DAYS[: values.shape[0]],
            "asset": assets if assets is not None else ASSETS[: values.shape[1]],
        },
    )


def slow_layout(criterion: xr.DataArray) -> xr.DataArray:
    return criterion.expand_dims(extra=[0])


def expected_marks(
    rows: npt.NDArray[np.float64], top: int, ascending: bool
) -> npt.NDArray[np.float64]:
    marks = np.zeros_like(rows)
    for day, row in enumerate(rows):
        order = np.argsort(row if ascending else -row, kind="stable")
        marks[day, order[:top]] = 1.0
    return marks


@pytest.fixture(scope="module")
def distinct_rows() -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(7)
    return np.array([rng.permutation(5) + rng.random(5) * 0.1 for _ in range(5)])


@pytest.mark.parametrize("top", [1, 3])
@pytest.mark.parametrize("ascending", [True, False])
def test_slow_path_marks_top_assets_like_numpy_argsort(
    distinct_rows: npt.NDArray[np.float64], top: int, ascending: bool
) -> None:
    criterion = slow_layout(criterion_of(distinct_rows))
    assert qnfilter._rank_all_times(make_ranks(), criterion, top, ascending) is None

    result = qnfilter.rank_assets_by(make_data(), criterion, top, ascending)

    assert result.dims == ("time", "asset")
    assert_array_equal(result.values, expected_marks(distinct_rows, top, ascending))


@pytest.mark.parametrize("top", [1, 3])
@pytest.mark.parametrize("ascending", [True, False])
def test_fast_and_slow_paths_agree(
    distinct_rows: npt.NDArray[np.float64], top: int, ascending: bool
) -> None:
    flat = criterion_of(distinct_rows)
    assert qnfilter._rank_all_times(make_ranks(), flat, top, ascending) is not None

    fast = qnfilter.rank_assets_by(make_data(), flat, top, ascending)
    slow = qnfilter.rank_assets_by(make_data(), slow_layout(flat), top, ascending)

    assert_array_equal(fast.values, expected_marks(distinct_rows, top, ascending))
    assert_array_equal(slow.values, fast.values)


@pytest.mark.parametrize("ascending", [True, False])
def test_transposed_two_dimensional_criterion_uses_fast_path(ascending: bool) -> None:
    rows = np.array([[3.0, 1.0, 2.0, 5.0, 4.0], [5.0, 4.0, 1.0, 2.0, 3.0]])
    criterion = criterion_of(rows).transpose("asset", "time")

    assert qnfilter._rank_all_times(make_ranks(), criterion, 2, ascending) is not None

    result = qnfilter.rank_assets_by(make_data(), criterion, 2, ascending)

    assert result.dims == ("time", "asset")
    expected = np.zeros((len(DAYS), len(ASSETS)))
    expected[:2] = expected_marks(rows, 2, ascending)
    assert_array_equal(result.values, expected)


# np.isin compares short label lists one by one and only sorts (and fails on mixed kinds) on longer ones
MONTH = pd.date_range("2024-01-01", periods=30, freq="D")


def test_criterion_days_as_iso_strings_are_found_among_dates(distinct_rows: npt.NDArray[np.float64]) -> None:
    rows = np.tile(distinct_rows, (6, 1))
    criterion = criterion_of(rows, times=MONTH).assign_coords(time=MONTH.strftime("%Y-%m-%d").to_numpy(dtype=str))

    result = qnfilter.rank_assets_by(make_data(MONTH), criterion, 2, True)

    assert_array_equal(result.values, expected_marks(rows, 2, True))


@pytest.mark.parametrize(
    ("data_times", "criterion_times"),
    [
        (MONTH, np.arange(30)),
        (MONTH, np.arange(30).astype("timedelta64[D]")),
        (MONTH.strftime("%Y-%m-%d").to_numpy(dtype=str), MONTH),
    ],
    ids=["int", "timedelta", "string_data_days"],
)
def test_criterion_days_of_another_kind_fail_with_key_error(data_times: object, criterion_times: object) -> None:
    data = make_data(MONTH).assign_coords(time=data_times)
    criterion = criterion_of(np.arange(150.0).reshape(30, 5), times=MONTH).assign_coords(time=criterion_times)

    with pytest.raises(KeyError, match="not all values found in index 'time'"):
        qnfilter.rank_assets_by(data, criterion, 1, True)


def test_criterion_without_time_index_fails_with_key_error() -> None:
    criterion = criterion_of(np.arange(10.0).reshape(2, 5)).drop_indexes("time")

    with pytest.raises(KeyError, match="no index found for coordinate 'time'"):
        qnfilter.rank_assets_by(make_data(), criterion, 1, True)


def test_string_data_values_get_string_marks() -> None:
    rows = np.array([[3.0, 1.0, 2.0, 5.0, 4.0], [5.0, 4.0, 1.0, 2.0, 3.0]])

    result = qnfilter.rank_assets_by(make_data().astype("U8"), criterion_of(rows), 1, True)

    marks = np.zeros((len(DAYS), len(ASSETS)))
    marks[:2] = expected_marks(rows, 1, True)
    assert result.dtype == np.dtype(object)
    assert_array_equal(result.values, np.where(marks == 1, "1", ""))


def test_assets_without_labels_are_marked_by_position_of_the_first_ones() -> None:
    # without asset labels the per-time path marks the first top_assets positions every day
    rows = np.array([[3.0, 1.0, 2.0, 5.0, 4.0], [5.0, 4.0, 1.0, 2.0, 3.0]])
    data = make_data().drop_vars("asset")
    criterion = criterion_of(rows).drop_vars("asset")

    result = qnfilter.rank_assets_by(data, criterion, 2, True)

    expected = np.zeros((len(DAYS), len(ASSETS)))
    expected[:2, :2] = 1.0
    assert_array_equal(result.values, expected)


@pytest.mark.parametrize(
    ("rows", "top", "ascending", "expected"),
    [
        ([[1, 1, 2, 3, 4]], 2, True, [[1, 1, 0, 0, 0]]),
        ([[1, 1, 2, 3, 4]], 1, True, [[0, 0, 0, 0, 0]]),
        ([[3, 3, 2, 1, 0]], 2, False, [[1, 1, 0, 0, 0]]),
        ([[5, 5, 5, 1, 9]], 2, True, [[0, 0, 0, 1, 0]]),
        ([[5, 5, 5, 1, 9]], 4, True, [[1, 1, 1, 1, 0]]),
    ],
)
def test_slow_path_ties_use_average_rank(
    rows: list[list[float]], top: int, ascending: bool, expected: list[list[float]]
) -> None:
    criterion = slow_layout(criterion_of(rows))

    result = qnfilter.rank_assets_by(make_data(DAYS[:1]), criterion, top, ascending)

    assert_array_equal(result.values, np.array(expected, dtype=np.float64))


def test_slow_path_leaves_unlisted_days_unmarked() -> None:
    rows = [[1.0, 2.0, 3.0, 4.0, 5.0]]
    criterion = slow_layout(criterion_of(rows, times=DAYS[1:2]))

    result = qnfilter.rank_assets_by(make_data(), criterion, 2, True)

    expected = np.zeros((5, 5))
    expected[1, :2] = 1.0
    assert_array_equal(result.values, expected)


@pytest.mark.parametrize(
    "case",
    [
        "empty_times",
        "duplicate_times",
        "duplicate_assets",
        "unknown_time",
        "unknown_asset",
        "extra_dimension",
        "other_dimension_name",
    ],
)
def test_fast_path_refuses_uncovered_layouts(case: str) -> None:
    rows = np.arange(10.0).reshape(2, 5)
    criterion = criterion_of(rows)
    if case == "empty_times":
        criterion = criterion_of(np.zeros((0, 5)), times=DAYS[:0])
    elif case == "duplicate_times":
        criterion = criterion_of(rows, times=DAYS[[0, 0]])
    elif case == "duplicate_assets":
        criterion = criterion_of(rows, assets=["a", "a", "c", "d", "e"])
    elif case == "unknown_time":
        criterion = criterion_of(rows, times=pd.DatetimeIndex([DAYS[0], "2030-01-01"]))
    elif case == "unknown_asset":
        criterion = criterion_of(rows, assets=["a", "b", "c", "d", "zzz"])
    elif case == "extra_dimension":
        criterion = slow_layout(criterion)
    else:
        criterion = criterion.rename(asset="f")

    assert qnfilter._rank_all_times(make_ranks(), criterion, 1, True) is None


def test_fast_path_refuses_duplicate_times_in_data() -> None:
    times = DAYS[[0, 0, 1, 2, 3]]
    criterion = criterion_of(np.arange(10.0).reshape(2, 5), times=DAYS[1:3])

    assert qnfilter._rank_all_times(make_ranks(times), criterion, 1, True) is None


def test_fast_path_refuses_duplicate_assets_in_data() -> None:
    criterion = criterion_of(np.arange(10.0).reshape(2, 5))

    ranks = make_ranks(assets=["a", "a", "c", "d", "e"])
    assert qnfilter._rank_all_times(ranks, criterion, 1, True) is None


@pytest.mark.parametrize("odd", [1, None])
def test_mixed_type_asset_labels_take_the_per_time_path(odd: int | None) -> None:
    assets = np.array(["a", odd, "c"], dtype=object)
    data = xr.DataArray(
        np.ones((1, 2, 3)),
        dims=["field", "time", "asset"],
        coords={"field": ["close"], "time": DAYS[:2], "asset": assets},
    )
    criterion = xr.DataArray(
        [[3.0, 1.0, 2.0], [1.0, 2.0, 3.0]], dims=["time", "asset"], coords={"time": DAYS[:2], "asset": assets}
    )
    ranks = xr.DataArray(np.zeros((2, 3)), dims=["time", "asset"], coords={"time": DAYS[:2], "asset": assets})
    assert qnfilter._rank_all_times(ranks, criterion, 1, True) is None

    result = qnfilter.rank_assets_by(data, criterion, 1, True)

    assert_array_equal(result.values, [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])


def test_rank_assets_by_subset_of_assets_and_days_keeps_data_layout() -> None:
    rows = [[9.0, 1.0, 5.0], [2.0, 8.0, 4.0]]
    criterion = criterion_of(rows, times=DAYS[1:3], assets=["e", "c", "a"])

    result = qnfilter.rank_assets_by(make_data(), criterion, 1, True)

    expected = np.zeros((5, 5))
    expected[1, 2] = 1.0
    expected[2, 4] = 1.0
    assert result.dims == ("time", "asset")
    assert_array_equal(result.values, expected)


@pytest.mark.parametrize("metric", ["zzz", "avg", "max", "sum"])
def test_calc_rolling_metric_rejects_unknown_metric(metric: str) -> None:
    close = criterion_of(np.arange(10.0).reshape(5, 2))

    with pytest.raises(ValueError, match=f"Unsupported metric: {metric}"):
        qnfilter.calc_rolling_metric(close, 2, metric)


def test_calc_rolling_metric_known_metrics_match_numpy() -> None:
    close = criterion_of(np.array([[1.0], [3.0], [8.0], [4.0]]))

    mean = qnfilter.calc_rolling_metric(close, 2, "mean").values[:, 0]
    std = qnfilter.calc_rolling_metric(close, 2, "std").values[:, 0]

    assert np.isnan(mean[0]) and np.isnan(std[0])
    assert_array_equal(mean[1:], [2.0, 5.5, 6.0])
    expected_std = [np.std(window) for window in ([1, 3], [3, 8], [8, 4])]
    assert_array_equal(std[1:], expected_std)

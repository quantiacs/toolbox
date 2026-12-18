from qnt.data.common import *
import datetime
import itertools
import json
import math
import time
from collections.abc import Generator, Sequence
from typing import Literal, TypeAlias, TypedDict, cast, overload

from qnt.data.common import (
    DEFAULT_TAIL,
    parse_date,
    parse_tail,
    request_with_retry,
    track_event,
)
from qnt.log import log_info

_JsonValue: TypeAlias = "bool | int | float | str | list[_JsonValue] | dict[str, _JsonValue] | None"
JsonObject: TypeAlias = dict[str, _JsonValue]


class _SecFactRequired(TypedDict):
    cik: str
    report_id: object
    report_type: str
    report_date: str
    fact_name: str
    period: str | list[str] | None
    period_length: float | None
    value: float | None


class SecFact(_SecFactRequired, total=False):
    segment: object
    unit: str | list[str] | None


def _parse_forms(js: str) -> list[JsonObject]:
    return cast("list[JsonObject]", json.loads(js))


def _parse_facts(js: str) -> list[SecFact]:
    return cast("list[SecFact]", json.loads(js))


def load_forms(
    ciks: list[str] | None = None,
    types: list[str] | None = None,
    facts: list[str] | None = None,
    skip_segment: bool = False,
    min_date: str | datetime.date | None = None,
    max_date: str | datetime.date | None = None,
    tail: datetime.timedelta | float | None = None,
) -> Generator[JsonObject]:
    """
    Load SEC Forms (Fundamental data)
    :param ciks: list of cik (you can get cik from asset id)
    :param types: list of form types: ['10-K', '10-Q', '10-K/A', '10-Q/A']
    :param facts: list of facts for extraction, for example: ['us-gaap:Goodwill']
    :param skip_segment: skip facts with segment
    :param min_date: min form date
    :param max_date: max form date
    :param tail: datetime.timedelta, tail size of data. min_date = max_date - tail
    :return: generator
    """
    track_event("DATA_SECGOV_FORMS")
    max_date = parse_date(max_date)

    if min_date is not None:
        min_date = parse_date(min_date)
    else:
        if tail is None:
            raise TypeError("tail must be specified when min_date is None")
        # numbers are days; any other tail (pd.Timedelta, np.timedelta64) is subtracted as given
        min_date = max_date - (parse_tail(tail) if isinstance(tail, (int, float)) else tail)

    params: dict[str, object] = {
        "ciks": list(set(ciks)) if ciks is not None else None,
        "types": list(set(types)) if types is not None else None,
        "facts": list(set(facts)) if facts is not None else None,
        "skip_segment": skip_segment,
        "min_date": min_date.isoformat(),
        "max_date": max_date.isoformat(),
    }
    go = True
    offset = 0
    while go:
        params_js = json.dumps(params)
        raw = request_with_retry("sec.gov/forms", params_js.encode())
        js = raw.decode()
        forms = _parse_forms(js)
        yield from forms
        go = len(forms) > 0
        offset += len(forms)
        params["offset"] = offset


@overload
def load_facts(
    ciks: Sequence[str | None],
    facts: list[str],
    types: list[str] | None = None,
    skip_segment: bool = False,
    period: str | None = None,
    columns: list[str] | None = None,
    min_date: str | datetime.date | None = None,
    max_date: str | datetime.date | None = None,
    tail: datetime.timedelta | float = DEFAULT_TAIL,
    group_by_cik: Literal[False] = False,
) -> Generator[SecFact]: ...


@overload
def load_facts(
    ciks: Sequence[str | None],
    facts: list[str],
    types: list[str] | None = None,
    skip_segment: bool = False,
    period: str | None = None,
    columns: list[str] | None = None,
    min_date: str | datetime.date | None = None,
    max_date: str | datetime.date | None = None,
    tail: datetime.timedelta | float = DEFAULT_TAIL,
    *,
    group_by_cik: Literal[True],
) -> Generator[tuple[str, list[SecFact]]]: ...


def load_facts(
    ciks: Sequence[str | None],
    facts: list[str],
    types: list[str] | None = None,
    skip_segment: bool = False,
    period: str | None = None,  # 'A', 'S', 'Q'
    columns: list[str] | None = None,
    min_date: str | datetime.date | None = None,
    max_date: str | datetime.date | None = None,
    tail: datetime.timedelta | float = DEFAULT_TAIL,
    group_by_cik: bool = False,
) -> Generator[SecFact | tuple[str, list[SecFact]]]:
    """
    Load SEC facts (Fundamental data)
    :param ciks: list of cik (you can get cik from asset id)
    :param types: list of form types: ['10-K', '10-Q', '10-K/A', '10-Q/A']
    :param facts: list of facts for extraction, for example: ['us-gaap:Goodwill']
    :param skip_segment: skip facts with segment
    :param period: fact periods ('Q', 'A' or 'S')
    :param columns: list of columns to load: ['fact_name','unit_type','unit','segment','period_type','period','period_length','report_type','report_url','report_date']
    :param min_date: min form date
    :param max_date: max form date
    :param tail: datetime.timedelta, tail size of data. min_date = max_date - tail
    :return: generator
    """
    track_event("DATA_SECGOV_FACTS")
    max_date = parse_date(max_date)

    min_date = parse_date(min_date) if min_date is not None else max_date - parse_tail(tail)

    params: dict[str, object] = {
        "ciks": [],
        "types": list(set(types)) if types is not None else None,
        "facts": list(set(facts)),
        "skip_segment": skip_segment,
        "columns": list(set(columns)) if columns is not None else None,
        "period": period,
        "min_date": min_date.isoformat(),
        "max_date": max_date.isoformat(),
    }

    max_batch_size = min(50, SECGOV_BATCH_SIZE // len(facts))
    log_info("load secgov facts...")
    t = time.time()
    for offset in range(0, len(ciks), max_batch_size):
        params["ciks"] = ciks[offset : offset + max_batch_size]
        params_js = json.dumps(params)
        raw = request_with_retry("sec.gov/facts", params_js.encode())
        js = raw.decode()
        loaded_facts = _parse_facts(js)
        if group_by_cik:
            loaded_facts = sorted(loaded_facts, key=lambda k: k["cik"])
            groups = itertools.groupby(loaded_facts, key=lambda f: f["cik"])
            for g in groups:
                yield (g[0], list(g[1]))
        else:
            yield from loaded_facts
        log_info(
            "fetched chunk",
            (offset // max_batch_size + 1),
            "/",
            math.ceil(len(ciks) / max_batch_size),
            math.ceil(time.time() - t),
            "s",
        )

    log_info("facts loaded.")


SECGOV_BATCH_SIZE = 2000

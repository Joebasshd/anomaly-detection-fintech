import time
from datetime import datetime

import pytest

from app.simulator import LOG_FORMATS, Event
from common.currency import CURRENCY_BY_SYMBOL
from common.parser import parse_record


FORMATS_WITHOUT_CURRENCY = (LOG_FORMATS[0], LOG_FORMATS[-1])


def expected_currency(render, symbol):
    return "GBP" if render in FORMATS_WITHOUT_CURRENCY else CURRENCY_BY_SYMBOL[symbol]


@pytest.mark.parametrize("render", LOG_FORMATS)
@pytest.mark.parametrize("currency", "$€£")
def test_every_simulated_format_parses_back_to_the_original(render, currency):
    event = Event(
        "user1001", datetime(2025, 8, 1, 9, 30, 5), "top-up", 1234.5, "Leeds", "Samsung Galaxy S10"
    )
    assert parse_record(render(event, currency)) == {
        "timestamp": "2025-08-01 09:30:05",
        "user_id": "user1001",
        "txn_type": "top-up",
        "txn_amount": 1234.5,
        "location": "Leeds",
        "device": "Samsung Galaxy S10",
        "currency": expected_currency(render, currency),
    }


@pytest.mark.parametrize("line", ["hello", "MALFORMED_LOG", "user1001 2025-07-05 deposit"])
def test_unreadable_lines_do_not_raise(line):
    assert parse_record(line)["txn_amount"] is None


def test_long_separator_run_does_not_hang_the_parser():
    started = time.perf_counter()
    parse_record("user1001 5.0" + "-" * 400 + "1")
    assert time.perf_counter() - started < 1

from decimal import Decimal

from loopear.d.budget import (
    HOURLY_CEILING_USD,
    MATCHED_STEPS,
    SAVE_EVERY,
    SMOKE_CHECKS,
    hourly_usd,
    price_under_ceiling,
    smoke_record_ok,
)


def test_price_ceiling_accepts_the_palmito_bid_and_rejects_a_richer_one():
    assert price_under_ceiling("uact", "571.353472")
    assert price_under_ceiling("uact", "657")
    assert hourly_usd(Decimal("657")) <= HOURLY_CEILING_USD
    assert not price_under_ceiling("uact", "800")
    assert not price_under_ceiling("uakt", "100")


def test_matched_run_is_four_equal_thousands_with_a_frequent_save():
    assert MATCHED_STEPS == 1000
    assert SAVE_EVERY == 100
    assert MATCHED_STEPS % SAVE_EVERY == 0


def test_smoke_record_requires_every_check_in_order():
    checks = [{"name": name, "ok": True} for name in SMOKE_CHECKS]
    assert smoke_record_ok({"ok": True, "checks": checks})
    flipped = [dict(item) for item in checks]
    flipped[3]["ok"] = False
    assert not smoke_record_ok({"ok": True, "checks": flipped})
    assert not smoke_record_ok({"ok": False, "checks": checks})
    assert not smoke_record_ok({"ok": True, "checks": list(reversed(checks))})
    assert not smoke_record_ok({"ok": True, "checks": checks[:-1]})

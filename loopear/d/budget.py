from decimal import Decimal

BLOCKS_PER_HOUR = Decimal("608.2470444733755")
HOURLY_CEILING_USD = Decimal("0.40")
MATCHED_STEPS = 1000
SAVE_EVERY = 100
SMOKE_CHECKS = (
    "lease_4090_under_40_cents",
    "ssh_up",
    "nvidia_smi_rtx_4090",
    "attention_step_finite",
    "slot_step_finite",
    "checkpoint_and_log_on_box",
    "copied_to_store",
    "lease_closed_readback",
)


def hourly_usd(uact_per_block: Decimal) -> Decimal:
    return uact_per_block * BLOCKS_PER_HOUR / Decimal(1_000_000)


def price_under_ceiling(denom: str, amount: str) -> bool:
    if denom != "uact":
        return False
    return hourly_usd(Decimal(amount)) <= HOURLY_CEILING_USD


def smoke_record_ok(payload: dict) -> bool:
    checks = payload.get("checks")
    if payload.get("ok") is not True or not isinstance(checks, list):
        return False
    if len(checks) != len(SMOKE_CHECKS):
        return False
    for expected, item in zip(SMOKE_CHECKS, checks):
        if not isinstance(item, dict):
            return False
        if item.get("name") != expected or item.get("ok") is not True:
            return False
    return True

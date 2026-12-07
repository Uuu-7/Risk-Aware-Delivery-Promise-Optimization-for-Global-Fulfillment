"""Explicit separation of decision-time inputs, historical events and label."""

import csv
from pathlib import Path

BASE_COLUMNS = (
    "pkg_no", "pkg_goods_cnt", "weight", "shpp_country_nm", "shpp_prvn_nm",
    "shpp_city_nm", "stk_cate_tp_nm", "shpp_chnl", "lgs_company_nm",
    "combine_flag", "combine_type", "start_airport_cd", "end_airport_cd",
    "mode_category", "pay_mthd", "business_tp", "operation_type", "route_cat",
    "sale_area", "send_country_nm", "shpp_post_no", "pay_time", "issue_time",
)
EVENT_COLUMNS = (
    "occupy_time", "pack_time", "preshpp_time", "closebox_time", "start_time",
    "task_finish_time", "sending_time", "goods_send_time", "combine_pkg_send_time",
    "fillcarshpp_time", "fillcarcmplt_time", "plantakeoff_time", "takeoff_time",
    "arrived_unload_place_time", "tran_arrival_time", "customs_clear_time",
    "outbound_transfer_time", "fully_released_time", "arrive_time", "noa",
    "arriving_gha", "stocked", "out_of_stock", "waiting_for_pick_up",
    "arriving_lm_hub", "fm_arrive_time", "fm_collect_time", "accept_time",
    "outsend_time", "shpp_time", "merchant_shpp_time", "subfillcar_time",
    "mainreceive_time", "subpack_time", "subclosebox_time", "subarrive_time",
    "status_7_time", "status_8_time", "wait_for_collect_time", "collectsign_time",
    "outsendcollectsign_time", "sub_transport_time_parsed", "sign_time",
)
LABEL = "y_total_hours"
TRAIN_COLUMNS = BASE_COLUMNS + EVENT_COLUMNS + (LABEL,)
FEATURE_COLUMNS = tuple(c for c in BASE_COLUMNS if c != "pkg_no")
PRED_COLUMNS = ("pkg_no", "pred_hours")
TRUTH_COLUMNS = ("pkg_no", "lgs_company_nm", LABEL)


class ContractError(ValueError):
    """An input or output violates the F4 data contract."""


def header(path: Path) -> tuple[str, ...]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        columns = tuple(next(csv.reader(handle), []))
    if not columns or len(columns) != len(set(columns)):
        raise ContractError(f"Empty or duplicate CSV columns: {path}")
    return columns


def check_schema(path: Path, kind: str) -> None:
    if kind not in {"train", "test"}:
        raise ContractError(f"Unknown data kind: {kind}")
    expected = TRAIN_COLUMNS if kind == "train" else BASE_COLUMNS
    actual = header(path)
    if actual != expected:
        raise ContractError(
            f"{kind} schema mismatch: missing={sorted(set(expected)-set(actual))}; "
            f"extra={sorted(set(actual)-set(expected))}; column order must match"
        )


def check_features(columns) -> None:
    forbidden = set(columns) - set(FEATURE_COLUMNS)
    if forbidden:
        raise ContractError(f"Forbidden decision-time features: {sorted(forbidden)}")

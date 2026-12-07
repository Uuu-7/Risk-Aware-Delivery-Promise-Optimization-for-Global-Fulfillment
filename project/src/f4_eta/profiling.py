"""Full-data P1 audit with bounded CSV parsing and exact summaries."""

from collections import Counter
from contextlib import ExitStack, closing
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import tomllib

import numpy as np
import pandas as pd

from .contracts import BASE_COLUMNS, EVENT_COLUMNS, FEATURE_COLUMNS, LABEL, TRAIN_COLUMNS, ContractError
from .data import iter_batches
from .evaluation import PROJECT_ROOT
from .temporal import Window, parse_time
from .temporal_audit import audit_split_files

CATEGORY_COLUMNS = tuple(c for c in FEATURE_COLUMNS if c not in {
    "weight", "pkg_goods_cnt", "pay_time", "issue_time"})
GROUP_COLUMNS = ("lgs_company_nm", "shpp_chnl", "shpp_prvn_nm", "pay_date", "issue_date")


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def numeric_summary(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    result = {"rows": len(values), "nonfinite": int((~np.isfinite(values)).sum())}
    if not len(finite):
        return result
    result.update({"min": float(finite.min()), "max": float(finite.max()), "mean": float(finite.mean())})
    result.update({f"q{int(q*100):02d}": float(np.quantile(finite, q)) for q in (0.01, 0.5, 0.9, 0.95, 0.97, 0.99)})
    return result


def coded(values, vocabulary):
    for value in pd.unique(values):
        if value not in vocabulary:
            vocabulary[value] = len(vocabulary)
    return values.map(vocabulary).to_numpy(dtype=np.int32)


def group_report(y, codes, vocabulary, path):
    frame = pd.DataFrame({"code": codes, "hours": y})
    grouped = frame.groupby("code").hours
    result = grouped.agg(count="size", mean="mean", minimum="min", maximum="max")
    quantiles = grouped.quantile([0.5, 0.9, 0.97, 0.99]).unstack()
    quantiles.columns = ["q50", "q90", "q97", "q99"]
    result = result.join(quantiles)
    inverse = {v: k for k, v in vocabulary.items()}
    result.index = result.index.map(inverse)
    result.index.name = "group"
    result.to_csv(path)


class SplitWriter:
    def __init__(self, windows, directory, stack):
        self.windows = windows
        self.directory = directory
        self.writers = {}
        self.stats = {}
        self.labels = {}
        self.providers = {}
        for window in windows:
            self.stats[window.name] = {"name": window.name, "purpose": window.purpose,
                **{k: str(getattr(window, k)) for k in (
                    "fit_cut", "calibration_end", "validation_start", "validation_end")},
                "roles": {}, "fit_unavailable": 0, "calibration_unavailable": 0,
                "validation_sign_at_or_after_start": 0,
                "validation_sign_at_or_after_end": 0,
                "role_overlap": 0, "fit_availability_violations": 0,
                "calibration_availability_violations": 0}
            for role in ("fit", "calibration", "validation"):
                path = directory / f"{window.name}_{role}.csv"
                handle = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
                writer = csv.writer(handle)
                writer.writerow(["row_id", "pkg_no"])
                self.writers[window.name, role] = writer
                self.stats[window.name]["roles"][role] = {"rows": 0, "path": str(path.relative_to(PROJECT_ROOT))}
                self.labels[window.name, role] = []
                self.providers[window.name, role] = Counter()

    def consume(self, batch, issue, sign, y, offset):
        for window in self.windows:
            masks = window.masks(issue, sign)
            stats = self.stats[window.name]
            role_sum = sum(masks[r].astype(int) for r in ("fit", "calibration", "validation"))
            stats["role_overlap"] += int((role_sum > 1).sum())
            stats["fit_availability_violations"] += int((masks["fit"] & ~(sign < window.fit_cut)).sum())
            stats["calibration_availability_violations"] += int((masks["calibration"] & ~(sign < window.validation_start)).sum())
            for role in ("fit_unavailable", "calibration_unavailable"):
                stats[role] += int(masks[role].sum())
            val = masks["validation"]
            stats["validation_sign_at_or_after_start"] += int((val & (sign >= window.validation_start)).sum())
            stats["validation_sign_at_or_after_end"] += int((val & (sign >= window.validation_end)).sum())
            for role in ("fit", "calibration", "validation"):
                mask = masks[role].to_numpy(dtype=bool)
                stats["roles"][role]["rows"] += int(mask.sum())
                ids = offset + np.flatnonzero(mask)
                self.writers[window.name, role].writerows(zip(ids, batch.pkg_no.to_numpy()[mask]))
                self.labels[window.name, role].append(y[mask])
                self.providers[window.name, role].update(batch.loc[masks[role], "lgs_company_nm"])

    def finish(self):
        results = []
        for window in self.windows:
            stats = self.stats[window.name]
            for role in ("fit", "calibration", "validation"):
                stats["roles"][role]["label_summary"] = numeric_summary(np.concatenate(self.labels[window.name, role]))
                stats["roles"][role]["service_provider_counts"] = dict(self.providers[window.name, role])
            fit_providers = self.providers[window.name, "fit"]
            val_providers = self.providers[window.name, "validation"]
            stats["validation_providers_unseen_in_fit"] = {
                k: v for k, v in val_providers.items() if k not in fit_providers}
            stats["all_roles_nonempty"] = all(stats["roles"][r]["rows"] > 0 for r in ("fit", "calibration", "validation"))
            results.append(stats)
        return results


def scan_dataset(path, kind, chunk_size, database, splits=None):
    columns = TRAIN_COLUMNS if kind == "train" else BASE_COLUMNS
    counts = {c: Counter() for c in CATEGORY_COLUMNS}
    missing = Counter({c: 0 for c in columns})
    time_columns = ("pay_time", "issue_time") + (EVENT_COLUMNS if kind == "train" else ())
    timestamps = {c: {"missing": 0, "invalid_nonempty": 0, "min": None, "max": None,
                       "before_issue": 0, "before_issue_by_at_most_2_seconds": 0,
                       "after_sign": 0} for c in time_columns}
    numbers = {c: [] for c in ("weight", "pkg_goods_cnt") + ((LABEL,) if kind == "train" else ())}
    number_errors = {c: Counter() for c in numbers}
    vocabularies = {c: {} for c in GROUP_COLUMNS}
    group_codes = {c: [] for c in GROUP_COLUMNS}
    checks = Counter()
    rows = 0
    mismatch_max_seconds = 0.0
    for batch in iter_batches(path, kind, columns=columns, chunk_size=chunk_size):
        n = len(batch)
        for c in columns:
            missing[c] += int(batch[c].eq("").sum())
        for c in CATEGORY_COLUMNS:
            counts[c].update(batch[c])
        blank_keys = batch.pkg_no.str.strip().eq("")
        checks["blank_pkg_no"] += int(blank_keys.sum())
        before = database.total_changes
        database.executemany("INSERT OR IGNORE INTO package_keys(kind, pkg_no) VALUES (?, ?)",
                             ((kind, key) for key in batch.pkg_no))
        checks["duplicate_pkg_no"] += n - (database.total_changes - before)
        database.commit()
        parsed = {c: parse_time(batch[c]) for c in ("pay_time", "issue_time")}
        if kind == "train":
            parsed["sign_time"] = parse_time(batch.sign_time)
        issue = parsed["issue_time"]
        any_inverted = np.zeros(n, dtype=bool)
        for c in time_columns:
            values = parsed[c] if c in parsed else parse_time(batch[c])
            stat = timestamps[c]
            stat["missing"] += int(batch[c].eq("").sum())
            stat["invalid_nonempty"] += int((batch[c].ne("") & values.isna()).sum())
            if values.notna().any():
                lo, hi = str(values.min()), str(values.max())
                stat["min"] = min(stat["min"], lo) if stat["min"] else lo
                stat["max"] = max(stat["max"], hi) if stat["max"] else hi
            if c in EVENT_COLUMNS:
                delta = (values - issue).dt.total_seconds()
                inverted = delta < 0
                stat["before_issue"] += int(inverted.sum())
                stat["before_issue_by_at_most_2_seconds"] += int((inverted & (delta >= -2)).sum())
                stat["after_sign"] += int((values > parsed["sign_time"]).sum())
                any_inverted |= inverted.to_numpy()
        checks["any_event_before_issue"] += int(any_inverted.sum())
        checks["issue_before_pay"] += int((issue < parsed["pay_time"]).sum())
        for c in numbers:
            values = pd.to_numeric(batch[c], errors="coerce").to_numpy(dtype=float)
            numbers[c].append(values)
            finite = np.isfinite(values)
            number_errors[c]["nonfinite"] += int((~finite).sum())
            number_errors[c]["nonpositive"] += int((finite & (values <= 0)).sum())
            if c == "pkg_goods_cnt":
                number_errors[c]["noninteger"] += int((finite & (values != np.floor(values))).sum())
        if kind == "train":
            y = numbers[LABEL][-1]
            sign = parsed["sign_time"]
            actual = (sign - parsed["pay_time"]).dt.total_seconds().to_numpy() / 3600
            differences = np.abs(actual - y) * 3600
            checks["label_mismatch_over_1_second"] += int((differences > 1).sum())
            if np.isfinite(differences).any():
                mismatch_max_seconds = max(mismatch_max_seconds, float(np.nanmax(differences)))
            checks["label_outside_open_0_2160"] += int((~np.isfinite(y) | (y <= 0) | (y >= 2160)).sum())
            for c in GROUP_COLUMNS:
                values = (parsed[c.removesuffix("_date") + "_time"].dt.strftime("%Y-%m-%d").fillna("INVALID")
                          if c.endswith("_date") else batch[c])
                group_codes[c].append(coded(values, vocabularies[c]))
            if splits:
                splits.consume(batch, issue, sign, y, rows)
        rows += n
        print(f"[P1] {kind}: {rows:,} rows scanned", flush=True)
    number_arrays = {c: np.concatenate(parts) for c, parts in numbers.items()}
    profile = {
        "rows": rows, "columns": len(columns), "missing_by_column": dict(missing),
        "checks": dict(checks), "timestamps": timestamps,
        "numeric": {c: {**numeric_summary(a), "checks": dict(number_errors[c])} for c, a in number_arrays.items()},
        "categories": {c: {"distinct_including_empty": len(counts[c]),
                           "distinct_nonempty": len(counts[c]) - int("" in counts[c]),
                           "constant_including_empty": len(counts[c]) == 1,
                           "top_20": counts[c].most_common(20)} for c in CATEGORY_COLUMNS},
    }
    if kind == "train":
        profile["label_timestamp_max_difference_seconds"] = mismatch_max_seconds
    return profile, counts, number_arrays, group_codes, vocabularies


def category_drift(train, test, output):
    records = []
    for c in CATEGORY_COLUMNS:
        a, b = train[c], test[c]
        n, m = a.total(), b.total()
        unknown = set(b) - set(a) - {""}
        unknown_rows = sum(b[k] for k in unknown)
        union = set(a) | set(b)
        tv = 0.5 * sum(abs(a[k] / n - b[k] / m) for k in union)
        records.append({"column": c, "train_distinct": len(a), "test_distinct": len(b),
                        "unseen_nonempty_categories": len(unknown), "unseen_rows": unknown_rows,
                        "unseen_row_rate": unknown_rows / m, "total_variation": tv})
        if c != "shpp_post_no":
            pd.DataFrame([{"value": k, "train_count": a[k], "test_count": b[k],
                           "train_share": a[k] / n, "test_share": b[k] / m,
                           "test_unseen_nonempty": k in unknown} for k in sorted(union)]).to_csv(
                               output / f"category_{c}.csv", index=False)
    frame = pd.DataFrame(records)
    frame.to_csv(output / "category_drift.csv", index=False)
    return records


def run_profile(config_path):
    started = time.monotonic()
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    d, p = config["data"], config["profile"]
    chunk_size = d["chunk_size"]
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ContractError("chunk_size must be a positive integer")
    if p.get("label_tolerance_seconds", 1) != 1:
        raise ContractError("P1 contract uses an explicit 1-second label tolerance")
    output, split_dir = [(PROJECT_ROOT / p[k]).resolve() for k in ("output_dir", "split_dir")]
    for directory in (output, split_dir):
        if not directory.is_relative_to(PROJECT_ROOT) or directory == PROJECT_ROOT:
            raise ContractError("P1 outputs must be project subdirectories")
        directory.mkdir(parents=True, exist_ok=True)
    windows = [Window.from_config(c) for c in config["windows"]]
    if not windows or len({w.name for w in windows}) != len(windows):
        raise ContractError("Windows must have distinct names")
    frozen = [w for w in windows if w.purpose == "frozen_acceptance"]
    if len(frozen) != 1 or frozen[0].validation_start != max(w.validation_start for w in windows):
        raise ContractError("Exactly one latest validation window must be frozen")
    ordered = sorted(windows, key=lambda w: w.validation_start)
    if any(a.validation_end > b.validation_start for a, b in zip(ordered, ordered[1:])):
        raise ContractError("Validation windows must not overlap")
    inputs = {k: (PROJECT_ROOT / d[k]).resolve() for k in ("train", "test")}
    fingerprints = {k: {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
                    for k, path in inputs.items()}
    save_json(output / "status.json", {"state": "running", "config": config, "inputs": fingerprints})
    # Exact key uniqueness and cross-split overlap without keeping millions of
    # package IDs in Python sets. Database is a generated, ignored artifact.
    with closing(sqlite3.connect(split_dir / "key_audit.sqlite")) as database, ExitStack() as stack:
        database.execute("DROP TABLE IF EXISTS package_keys")
        database.execute("CREATE TABLE package_keys(kind TEXT, pkg_no TEXT, PRIMARY KEY(kind,pkg_no)) WITHOUT ROWID")
        database.execute("PRAGMA cache_size=-32768")
        splits = SplitWriter(windows, split_dir, stack)
        train, train_counts, train_numbers, groups, vocabularies = scan_dataset(
            inputs["train"], "train", chunk_size, database, splits)
        y = train_numbers[LABEL]
        for c in GROUP_COLUMNS:
            group_report(y, np.concatenate(groups[c]), vocabularies[c], output / f"train_by_{c}.csv")
        del train_numbers, groups, y
        test, test_counts, _, _, _ = scan_dataset(inputs["test"], "test", chunk_size, database)
        overlap = database.execute(
            "SELECT COUNT(*) FROM package_keys a JOIN package_keys b ON a.pkg_no=b.pkg_no WHERE a.kind='train' AND b.kind='test'"
        ).fetchone()[0]
        split_stats = splits.finish()
    for stats in split_stats:
        for role in stats["roles"].values():
            role["sha256"] = sha256(PROJECT_ROOT / role["path"])
    drift = category_drift(train_counts, test_counts, output)
    print("[P1] Independently re-reading raw decisions to audit persisted split files", flush=True)
    persisted_audit = audit_split_files(inputs["train"], windows, split_stats, chunk_size)
    checks = {
        "train_row_count": train["rows"] == d["expected_train_rows"],
        "test_row_count": test["rows"] == d["expected_test_rows"],
        "train_unique_nonempty_keys": not train["checks"]["blank_pkg_no"] and not train["checks"]["duplicate_pkg_no"],
        "test_unique_nonempty_keys": not test["checks"]["blank_pkg_no"] and not test["checks"]["duplicate_pkg_no"],
        "train_test_key_disjoint": overlap == 0,
        "labels_valid": train["checks"]["label_outside_open_0_2160"] == 0,
        "label_matches_sign_minus_pay": train["checks"]["label_mismatch_over_1_second"] == 0,
        "required_times_valid": all(profile["timestamps"][c]["missing"] == 0 and
                                    profile["timestamps"][c]["invalid_nonempty"] == 0
                                    for profile, cols in ((train, ("pay_time", "issue_time", "sign_time")),
                                                          (test, ("pay_time", "issue_time"))) for c in cols),
        "service_provider_nonempty": train["missing_by_column"]["lgs_company_nm"] == 0 and test["missing_by_column"]["lgs_company_nm"] == 0,
        "nonempty_disjoint_temporally_safe_roles": all(
            s["all_roles_nonempty"] and s["role_overlap"] == 0 and
            s["fit_availability_violations"] == 0 and s["calibration_availability_violations"] == 0 for s in split_stats),
        "persisted_split_files_independently_audited": persisted_audit["passed"],
        "inputs_unchanged_during_scan": all(sha256(path) == fingerprints[k]["sha256"] for k, path in inputs.items()),
    }
    manifest = {
        "state": "complete" if all(checks.values()) else "failed_acceptance",
        "elapsed_seconds": time.monotonic() - started, "config": config, "inputs": fingerprints,
        "checks": checks, "train_test_key_overlap": overlap, "train": train, "test": test,
        "category_drift": drift, "windows": split_stats,
        "persisted_split_audit": persisted_audit,
        "features": list(FEATURE_COLUMNS), "excluded_inputs": ["pkg_no", *EVENT_COLUMNS, LABEL],
        "historical_policy": "Other parcels only: issue_time < target.issue_time and sign_time < target.issue_time; every event used must also precede target.issue_time. Exclude negative stage durations. Never use global profile summaries as fold features.",
        "validation_policy": "All validation labels retained, irrespective of sign_time; latest window reserved for model acceptance, no model fitted or scored in P1.",
        "calibration_policy": "Model fixed at fit_cut; calibration issue in [fit_cut,calibration_end), sign_time < validation_start. Excluded not-yet-known labels are reported; observed calibration has slow-parcel selection bias.",
        "software": {"numpy": np.__version__, "pandas": pd.__version__},
        "code_sha256": {name: sha256(PROJECT_ROOT / "src/f4_eta" / name)
                        for name in ("profiling.py", "temporal.py", "temporal_audit.py", "contracts.py")},
    }
    save_json(output / "summary.json", manifest)
    save_json(split_dir / "manifest.json", {k: manifest[k] for k in (
        "state", "inputs", "windows", "features", "historical_policy", "validation_policy", "calibration_policy", "code_sha256")})
    render_report(manifest, output / "README.md")
    save_json(output / "status.json", {"state": manifest["state"], "checks": checks})
    if not all(checks.values()):
        raise ContractError(f"P1 acceptance failed: {[k for k,v in checks.items() if not v]}; see {output / 'summary.json'}")
    return {"state": manifest["state"], "output_dir": str(output), "split_dir": str(split_dir),
            "train_rows": train["rows"], "test_rows": test["rows"], "checks": checks,
            "elapsed_seconds": manifest["elapsed_seconds"]}


def render_report(m, path):
    train, test = m["train"], m["test"]
    lines = ["# P1 全量数据剖析与时间验证", "", "本报告由全量扫描生成。所有分位数为精确样本分位数，非抽样估计。", "",
             f"训练集 {train['rows']:,} 行、{train['columns']} 列；测试集 {test['rows']:,} 行、{test['columns']} 列。",
             f"训练和测试键交集 {m['train_test_key_overlap']}。扫描与输出共耗时 {m['elapsed_seconds']:.1f} 秒。", "",
             "## 数据验收", "", "| 检查 | 结果 |", "| --- | --- |"]
    lines.extend(f"| {k} | {'通过' if v else '失败'} |" for k, v in m["checks"].items())
    lines += ["", "## 标签与数值", "", "| 数据 | 字段 | 均值 | Q50 | Q90 | Q97 | Q99 | 最小 | 最大 | 非正数 | 非有限 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for kind, profile in (("train", train), ("test", test)):
        for c, s in profile["numeric"].items():
            lines.append(f"| {kind} | {c} | {s.get('mean', 0):.3f} | {s.get('q50',0):.3f} | {s.get('q90',0):.3f} | {s.get('q97',0):.3f} | {s.get('q99',0):.3f} | {s.get('min',0):.3f} | {s.get('max',0):.3f} | {s['checks'].get('nonpositive',0)} | {s['nonfinite']} |")
    lines += ["", f"标签与签收减支付的最大差异为 {train['label_timestamp_max_difference_seconds']:.6f} 秒，验收容差 1 秒。", "",
              "## 时间覆盖与节点倒挂", "", "| 数据 | 字段 | 最早 | 最晚 | 缺失 | 非空解析失败 | 早于流入 | 其中仅早 1—2 秒 | 晚于签收 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for kind, profile in (("train", train), ("test", test)):
        for c, s in profile["timestamps"].items():
            lines.append(f"| {kind} | {c} | {s['min'] or '无'} | {s['max'] or '无'} | {s['missing']} | {s['invalid_nonempty']} | {s['before_issue']} | {s['before_issue_by_at_most_2_seconds']} | {s['after_sign']} |")
    lines += ["", f"训练集有 {train['checks'].get('any_event_before_issue',0):,} 个包裹至少一个节点早于流入。节点倒挂不放宽特征禁用规则；晚于签收的记录也须在历史统计可用时间检查中剔除。", "",
              "## 类别缺失与漂移", "", "未知类别仅统计非空编码；空值另列。总变差距离为训练/测试类别占比分布差异的描述量，不表示预测误差。", "",
              "| 字段 | 训练类别数含空 | 测试类别数含空 | 训练缺失 | 测试缺失 | 测试新类别 | 新类别行占比 | 总变差 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for d in m["category_drift"]:
        c = d["column"]
        lines.append(f"| {c} | {d['train_distinct']} | {d['test_distinct']} | {train['missing_by_column'][c]} | {test['missing_by_column'][c]} | {d['unseen_nonempty_categories']} | {d['unseen_row_rate']:.4%} | {d['total_variation']:.6f} |")
    constants = [c for c, s in train["categories"].items() if s["constant_including_empty"]]
    lines += ["", f"全训练集常量类别列：{', '.join(constants) or '无'}。是否移除必须在各折拟合侧重新判断；全量剖析不提供监督特征。", "",
              "## 时间切分", "", "所有区间左闭右开，时间保持 CSV 原始时钟；数据未声明时区，不做时区转换。",
              "拟合在 fit_cut 固定模型；校准包裹流入在 fit_cut 至 calibration_end，且只用 validation_start 前已签收标签。中间保留标签成熟间隔。验证包裹完整保留，禁止根据签收时间删除慢件。", "",
              "| 窗口 | 拟合截止 | 校准结束 | 验证开始 | 验证结束 | 拟合 | 校准可知 | 校准未可知 | 验证 | 验证结束后签收仍保留 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in m["windows"]:
        lines.append(f"| {s['name']} | {s['fit_cut']} | {s['calibration_end']} | {s['validation_start']} | {s['validation_end']} | {s['roles']['fit']['rows']} | {s['roles']['calibration']['rows']} | {s['calibration_unavailable']} | {s['roles']['validation']['rows']} | {s['validation_sign_at_or_after_end']} |")
    lines += ["", "校准可观测标签仍受慢件选择偏差影响，不能声称无条件覆盖保证；每折可知/不可知数量与各角色标签分布见 summary.json。frozen 窗口仅做数据完整性审计，尚未用于训练、调参或模型评分。", "",
              "## 使用方式与限制", "",
              "- 切分 CSV 仅包含从 0 开始的数据行号 row_id 和包裹键，不含特征或标签。manifest.json 保存输入 SHA256、切分边界、角色样本量和清单哈希。",
              "- 读取清单后必须使用独立的 decision_features 白名单生成模型输入，不能把 sign_time 或本报告统计量直接输入模型。",
              "- 历史统计只允许其他已签收历史包裹；issue_time、sign_time 和统计使用的所有事件均须严格早于目标流入。阶段负耗时不纳入统计。",
              "- 服务商、渠道、州、支付日期、流入日期的标签均值与尾部分位数见 train_by_*.csv；类别占比明细见 category_*.csv。邮编只保留摘要，避免输出海量编码明细。",
              "- 原始数据仅包含已签收且标签小于 90 天的训练包裹；近期支付批次的尾部与真实全体订单可能不同。本报告不能恢复缺失慢件，也不证明模型泛化。",
              "- 本阶段未训练模型，未生成正式提交预测。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")

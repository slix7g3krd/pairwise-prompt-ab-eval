"""提示词 A/B 评测核心模块。

设计目标（对应六个修复点）：
- 对比按同参数：A/B 两次生成必须使用完全相同的模型参数，否则结果不可比。
- 评分按维度拆解：不按单一平均分，按维度（准确性/相关性/流畅性等）分别统计。
- 评测按样本独立：每条样本独立评分、独立存档，切换样本不会互相覆盖。
- 导出按样本编号：导出结果以 sample_id 为主键，保证评分和样本对得上号。
- 进度按本地保存：评分进度实时写入本地 JSON，关闭页面后可恢复。
- 结果按盲评隐藏：评测界面只显示匿名标签（Response 1/2），版本身份单独保管。

约定：
- 样本：{"id": ..., "input": ...}
- 评分记录：{"sample_id", "version", "dimension", "score"}
- 生成参数：model / temperature / top_p / max_tokens / seed
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile

DEFAULT_DIMENSIONS = ("accuracy", "relevance", "fluency")
PARAM_KEYS = ("model", "temperature", "top_p", "max_tokens", "seed")
BLIND_LABELS = ("Response 1", "Response 2")
DEFAULT_PROGRESS_PATH = os.path.join(tempfile.gettempdir(), "abeval_progress.json")


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _as_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def _canonical_params(params):
    """提取参与对比的生成参数，忽略无关字段。"""
    params = _as_dict(params)
    return {k: params.get(k) for k in PARAM_KEYS if k in params}


def _empty_state():
    return {"samples": [], "versions": [], "params": {}, "scores": []}


# ---------------------------------------------------------------------------
# 六个修复点
# ---------------------------------------------------------------------------

def abe_same_params(spec):
    """对比按同参数：校验 A/B 两次生成的参数完全一致。

    输入：{"run_a": {...params}, "run_b": {...params}}（也接受 "a"/"b" 键）。
    返回：{"ok": bool, "diffs": [{"param", "a", "b"}], "params": 规范参数}。
    """
    spec = _as_dict(spec)
    run_a = spec.get("run_a", spec.get("a", {}))
    run_b = spec.get("run_b", spec.get("b", {}))
    pa, pb = _canonical_params(run_a), _canonical_params(run_b)

    diffs = [
        {"param": k, "a": pa.get(k), "b": pb.get(k)}
        for k in sorted(set(pa) | set(pb))
        if pa.get(k) != pb.get(k)
    ]
    return {"ok": not diffs, "diffs": diffs, "params": pa if not diffs else {}}


def abe_dimension_score(scores):
    """评分按维度拆解：按 版本 × 维度 分别求均值与计数，而非单一总分。

    输入：评分记录列表，或 {version: {dimension: [分数...]}}。
    返回：{version: {dimension: {"mean": float, "count": int}}}。
    """
    buckets = {}
    if isinstance(scores, dict):
        for version, dims in _as_dict(scores).items():
            for dim, values in _as_dict(dims).items():
                for v in _as_list(values):
                    buckets.setdefault(version, {}).setdefault(dim, []).append(v)
    else:
        for rec in _as_list(scores):
            rec = _as_dict(rec)
            version, dim = rec.get("version"), rec.get("dimension")
            if version is None or dim is None or "score" not in rec:
                continue
            buckets.setdefault(version, {}).setdefault(dim, []).append(rec["score"])

    return {
        version: {
            dim: {"mean": sum(vals) / len(vals), "count": len(vals)}
            for dim, vals in dims.items()
            if vals
        }
        for version, dims in buckets.items()
    }


def abe_sample_independent(scores):
    """评测按样本独立：按 sample_id 分组，每条样本的评分互不干扰。

    返回：{sample_id: {version: {dimension: score}}}。
    同一样本同一版本同一维度重复评分时，后者覆盖前者（仅限该样本内），
    绝不影响其他样本。
    """
    by_sample = {}
    for rec in _as_list(scores):
        rec = _as_dict(rec)
        sid = rec.get("sample_id", rec.get("id"))
        version, dim = rec.get("version"), rec.get("dimension")
        if sid is None or version is None or dim is None or "score" not in rec:
            continue
        by_sample.setdefault(sid, {}).setdefault(version, {})[dim] = rec["score"]
    return by_sample


def abe_export_id(records):
    """导出按样本编号：每条导出记录以 sample_id 为主键，按编号排序。

    缺少编号的记录不静默丢弃，标记 error 字段附在末尾，便于排查。
    """
    rows, bad = [], []
    for rec in _as_list(records):
        rec = dict(_as_dict(rec))
        sid = rec.get("sample_id", rec.get("id"))
        if sid is None:
            rec["error"] = "missing_sample_id"
            bad.append(rec)
            continue
        rec["sample_id"] = sid
        rec.pop("id", None)
        rows.append(rec)
    rows.sort(key=lambda r: str(r["sample_id"]))
    return rows + bad


def abe_progress_local(state, path=None):
    """进度按本地保存：把评测状态写入本地 JSON，可断电/关页恢复。

    - state 为 dict：保存并返回 {"saved", "path", "state"}。
    - state 为 None：从 path 读取并返回恢复的状态；不存在则返回 None。
    - 其他标量：包装为 {"value": ...} 保存。
    """
    if isinstance(state, str) and path is None:
        state, path = None, state
    path = path or _as_dict(state).get("path") or DEFAULT_PROGRESS_PATH

    if state is None:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    payload = state if isinstance(state, dict) else {"value": state}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, sort_keys=True)
    os.replace(tmp, path)  # 原子替换，避免写一半损坏
    return {"saved": True, "path": path, "state": payload}


def abe_blind_mode(pairs, seed=0):
    """结果按盲评隐藏：输出匿名化视图，版本身份放在独立的 key 中。

    输入：[{"sample_id", "a": 输出A, "b": 输出B}, ...] 或 {"pairs": [...]}。
    返回：{
      "views": [{"sample_id", "options": [{"label", "text"}]}],   # 给评测页用
      "key":   {sample_id: {label: version}},                     # 揭晓用，分开保管
    }
    同一 seed 下顺序确定，可复现。
    """
    if isinstance(pairs, dict):
        pairs = pairs.get("pairs", [])
    rng = random.Random(seed)
    views, key = [], {}
    for pair in _as_list(pairs):
        pair = _as_dict(pair)
        sid = pair.get("sample_id", pair.get("id"))
        options = [("a", pair.get("a")), ("b", pair.get("b"))]
        rng.shuffle(options)
        view_opts, mapping = [], {}
        for label, (version, text) in zip(BLIND_LABELS, options):
            view_opts.append({"label": label, "text": text})
            mapping[label] = version
        views.append({"sample_id": sid, "options": view_opts})
        key[sid] = mapping
    return {"views": views, "key": key}


# ---------------------------------------------------------------------------
# 流水线
# ---------------------------------------------------------------------------

def load_abeval(source):
    """加载评测配置：dict 直接规范化；str 视为 JSON 文件路径读取。"""
    if isinstance(source, str) and os.path.exists(source):
        with open(source, "r", encoding="utf-8") as f:
            source = json.load(f)
    cfg = _as_dict(source)
    state = _empty_state()
    state["samples"] = _as_list(cfg.get("samples"))
    state["versions"] = _as_list(cfg.get("versions")) or ["a", "b"]
    state["params"] = _canonical_params(cfg.get("params"))
    state["dimensions"] = list(cfg.get("dimensions") or DEFAULT_DIMENSIONS)
    return state


def build_abeval(config):
    """由配置构建评测计划：先强制同参数，再展开 样本 × 版本 任务。"""
    cfg = _as_dict(config)
    versions = _as_list(cfg.get("versions")) or ["a", "b"]
    params = _canonical_params(cfg.get("params"))

    # 若各版本自带参数，必须一致，否则计划不可构建
    per_version = {v: _canonical_params(_as_dict(cfg.get(v))) for v in versions}
    per_version = {v: p for v, p in per_version.items() if p}
    if len(per_version) >= 2:
        ref = versions[0]
        check = abe_same_params({"run_a": per_version.get(ref, params),
                                 "run_b": per_version.get(versions[1], params)})
        if not check["ok"]:
            return {"ok": False, "diffs": check["diffs"], "tasks": []}

    tasks = [
        {"sample_id": _as_dict(s).get("id"), "version": v, "params": dict(params)}
        for s in _as_list(cfg.get("samples"))
        for v in versions
    ]
    return {
        "ok": True,
        "params": params,
        "dimensions": list(cfg.get("dimensions") or DEFAULT_DIMENSIONS),
        "tasks": tasks,
    }


def render_abeval(plan):
    """渲染评测视图：按样本组织、盲评匿名标签，不暴露版本身份。"""
    plan = _as_dict(plan)
    pairs = plan.get("pairs", plan.get("views", plan.get("tasks", [])))
    return abe_blind_mode(pairs, seed=plan.get("seed", 0))["views"]


def validate_abeval(state):
    """校验评测状态：样本编号已知、维度合法、无重复评分、分数为数值。"""
    state = _as_dict(state)
    known_ids = {_as_dict(s).get("id") for s in _as_list(state.get("samples"))}
    known_ids.discard(None)
    dims = set(state.get("dimensions") or DEFAULT_DIMENSIONS)
    errors, seen = [], set()

    for i, rec in enumerate(_as_list(state.get("scores"))):
        rec = _as_dict(rec)
        sid, ver, dim = rec.get("sample_id"), rec.get("version"), rec.get("dimension")
        if sid is None:
            errors.append(f"scores[{i}]: 缺少 sample_id")
        elif known_ids and sid not in known_ids:
            errors.append(f"scores[{i}]: 未知样本 {sid!r}")
        if dim is None:
            errors.append(f"scores[{i}]: 缺少 dimension")
        elif dim not in dims:
            errors.append(f"scores[{i}]: 未知维度 {dim!r}")
        if not isinstance(rec.get("score"), (int, float)):
            errors.append(f"scores[{i}]: score 不是数值")
        key = (sid, ver, dim)
        if key in seen:
            errors.append(f"scores[{i}]: 重复评分 {key}")
        seen.add(key)
    return {"ok": not errors, "errors": errors}


def metrics_abeval(state):
    """汇总指标：维度均分 + 逐样本胜负（每样本独立比较后再计数）。"""
    state = _as_dict(state)
    scores = _as_list(state.get("scores"))
    by_dim = abe_dimension_score(scores)
    by_sample = abe_sample_independent(scores)

    wins = {}
    for versions in by_sample.values():
        totals = {v: sum(d.values()) for v, d in versions.items() if d}
        if len(totals) < 2:
            continue
        best = max(totals.values())
        leaders = [v for v, t in totals.items() if t == best]
        if len(leaders) > 1:
            for v in totals:
                wins.setdefault(v, {"win": 0, "tie": 0, "loss": 0})["tie"] += 1
        else:
            for v in totals:
                slot = "win" if v == leaders[0] else "loss"
                wins.setdefault(v, {"win": 0, "tie": 0, "loss": 0})[slot] += 1
    return {"by_dimension": by_dim, "head_to_head": wins}


def audit_abeval(state):
    """一致性审计：参数一致、评分合法、导出对得上样本。"""
    state = _as_dict(state)
    checks = {}
    if "run_a" in state or "run_b" in state or "a" in state or "b" in state:
        checks["same_params"] = abe_same_params(state)["ok"]
    checks["validate"] = validate_abeval(state)
    exported = abe_export_id(state.get("scores"))
    checks["export_rows"] = len(exported)
    checks["export_unmatched"] = sum(1 for r in exported if "error" in r)
    ok = checks["validate"]["ok"] and checks.get("same_params", True) \
        and checks["export_unmatched"] == 0
    return {"ok": ok, "checks": checks}


def fallback_abeval(payload):
    """兜底恢复：本地进度缺失或损坏时，返回全新空状态而不是崩溃。"""
    path = _as_dict(payload).get("path") or (
        payload if isinstance(payload, str) else DEFAULT_PROGRESS_PATH)
    try:
        state = abe_progress_local(None, path)
        if isinstance(state, dict):
            state.setdefault("recovered", True)
            return state
    except (OSError, ValueError):
        pass
    state = _empty_state()
    state["recovered"] = False
    return state


def determinism_abeval(payload):
    """确定性序列化：键排序、紧凑分隔符，同一输入必得同一哈希。"""
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), default=str)
    return {"canonical": canonical,
            "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}


def replay_abeval(events):
    """事件回放：按顺序应用 init/score 事件，重建评测状态（用于恢复进度）。"""
    state = _empty_state()
    for ev in _as_list(events):
        ev = _as_dict(ev)
        op = ev.get("op")
        if op == "init":
            state["samples"] = _as_list(ev.get("samples"))
            state["versions"] = _as_list(ev.get("versions")) or state["versions"]
            state["params"] = _canonical_params(ev.get("params"))
        elif op == "score":
            rec = {k: ev[k] for k in ("sample_id", "version", "dimension", "score")
                   if k in ev}
            # 同 (sample, version, dimension) 重放时去重，后者为准
            key = (rec.get("sample_id"), rec.get("version"), rec.get("dimension"))
            state["scores"] = [
                r for r in state["scores"]
                if (r.get("sample_id"), r.get("version"), r.get("dimension")) != key
            ]
            state["scores"].append(rec)
    return state

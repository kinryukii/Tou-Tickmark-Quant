"""Paired development evaluation for the T1 / T2 daily A2 study."""
import numpy as np

from . import storage, t2_tech_metrics as metrics, t2_tech_scoring as paired
from .layout import safe_child


NAMES = {"SPY": "SPY", "QQQ": "QQQ", "sector": "一级行业", "tech": "科技 ETF", "anchor": "主题锚"}
ERROR_REF = {"SPY": "历史均值", "QQQ": "历史均值", "sector": "零超额",
             "tech": "原分层模型", "anchor": "原分层模型"}


def _ranking(days, y, ref, pred):
    common = np.isfinite(y) & np.isfinite(ref) & np.isfinite(pred)
    a, b = (metrics.daily_rank(y, x, common) for x in (ref, pred))
    valid = np.isfinite(a["ic"]) & np.isfinite(b["ic"])
    years = np.asarray([d[:4] for d in days])

    def stats(mask):
        if not mask.any():
            return {}
        ic, spread = ([float(v[k][mask].mean()) for v in (a, b)] for k in ("ic", "spread"))
        return dict(dates=int(mask.sum()), ic=ic, gain_ic=ic[1]-ic[0],
                    spread_bp=spread, gain_spread_bp=spread[1]-spread[0])

    result = paired.limits(days, common.sum(1) * valid)
    result.update(stats(valid), ic_gain_ci=paired.interval(b["ic"]-a["ic"], valid),
                  spread_gain_ci=paired.interval(b["spread"]-a["spread"], valid),
                  years={str(t): stats(valid & (years == t)) for t in sorted(set(years[valid]))})
    return result


def _evaluate(panels):
    groups = {}
    for key in ("market", "sector", "tech"):
        p = panels[key]
        days, symbols = list(p["days"]), list(p["symbols"])
        y, pred, ref = (np.asarray(p[k], dtype=float) for k in ("y", "pred", "ref"))
        if (not days or days != sorted(set(days)) or days[-1] >= paired.src.CUT
                or not symbols or len(set(symbols)) != len(symbols)
                or any(x.shape != (len(days), len(symbols)) or np.isinf(x).any() for x in (y, pred, ref))):
            raise ValueError("Invalid development panel " + key)
        views = {key: np.ones(len(symbols), dtype=bool)}
        if key == "market":
            views = {s: np.asarray(symbols) == s for s in ("SPY", "QQQ")}
            if set(symbols) != set(views):
                raise ValueError("Expected SPY and QQQ")
        if key == "tech":
            mask = np.asarray(p["anchor"])
            if mask.shape != (len(symbols),) or mask.dtype != bool or not mask.any():
                raise ValueError("Invalid theme anchors")
            views["anchor"] = mask
        for group, cols in views.items():
            actual, a2, base = (x[:, cols] for x in (y, pred, ref))
            control = np.zeros_like(base) if key == "sector" else base
            error = paired.compare(days, actual, control, a2, detail=True)
            rank = _ranking(days, actual, base, a2) if key != "market" else {}
            observed, forecast, baseline = map(np.isfinite, (actual, a2, base))
            masks = dict(observed=observed, predicted=forecast, reference=baseline,
                         scored=observed & forecast, paired=observed & forecast & np.isfinite(control),
                         common=observed & forecast & baseline)
            by_symbol = {s: {k: int(v[:, j].sum()) for k, v in masks.items()}
                         for j, s in enumerate(np.asarray(symbols)[cols].tolist())}
            groups[group] = dict(error=error, rank=rank, error_ref=ERROR_REF[group],
                                 rank_ref="20 日相对强弱" if key == "sector" else ERROR_REF[group] if rank else None,
                                 grid=actual.size, predicted=int(forecast.sum()), scored=int((observed & forecast).sum()),
                                 by_symbol=by_symbol)
    return groups


def _short(group):
    e, r = group["error"], group["rank"]
    out = {k: e.get(k) for k in ("rows", "dates", "mae_bp", "gain_mae_bp", "mae_gain_ci")}
    if r:
        out.update(rank_dates=r["dates"], ic=r.get("ic"), gain_ic=r.get("gain_ic"), ic_gain_ci=r["ic_gain_ci"])
    return out


def _num(x, digits=2):
    return "—" if x is None else f"{x:.{digits}f}"


def _pair(values, digits=2):
    return " → ".join(_num(x, digits) for x in values) if values else "—"


def _gain(x, ci, digits=2):
    if x is None:
        return "—"
    if ci is None:
        return f"{_num(x, digits)}（区间不足）"
    direction = "改善" if ci[0] > 0 else "变差" if ci[1] < 0 else "方向未定"
    return f"{_num(x, digits)} [{_num(ci[0], digits)}, {_num(ci[1], digits)}] {direction}"


def _report(run, groups):
    lines = ["# T1、T2 量价预测的开发期比较", "", f"训练标识 `{run}`", "",
             "T1 预测 SPY 和 QQQ 各自的五日收益。T2 一级行业预测相对 SPY 的收益，科技 ETF 和各主题锚预测相对 XLK 的收益。"
             "持有期从次日开盘至第五个交易日收盘。主题锚属于科技 ETF，单独排名，不能重复合计。", "",
             "## 预测误差与覆盖", "",
             "覆盖按标的日计。全表按完整日历统计，可能包含上市前、历史不足及尚无结果的日期。可评分要求 A2 预测与实际收益齐全，配对再要求误差基准可得。"
             "箭头从基准指向 A2。平均绝对误差（MAE）和降幅均用基点表示，1 基点等于 0.01 个百分点。", "",
             "|范围|误差基准|全表|有预测|可评分|配对|配对日期|MAE|降幅及 95% 区间|",
             "|---|---|---:|---:|---:|---:|---|---:|---|"]
    for k, g in groups.items():
        e = g["error"]
        span = f"{e['first']} 至 {e['last']}（{e['dates']} 日）" if e["dates"] else "—"
        lines.append(f"|{NAMES[k]}|{g['error_ref']}|{g['grid']:,}|{g['predicted']:,}|{g['scored']:,}|"
                     f"{e['rows']:,}|{span}|{_pair(e.get('mae_bp'))}|{_gain(e.get('gain_mae_bp'), e.get('mae_gain_ci'))}|")
    lines += ["", "## 行业与科技排序", "",
              "每日只比较两种方法和实际收益都齐全的标的，至少三项且排名有差异。IC 是预测与实际收益的 Spearman 秩相关。"
              "首尾差为每日并列首名与末名的平均实际收益之差，单位为基点。一级行业的 20 日相对强弱仅作排序基准。", "",
              "|范围|排序基准|配对日|IC|IC 增量及 95% 区间|首尾差|",
              "|---|---|---:|---:|---|---:|"]
    for k, g in groups.items():
        r = g["rank"]
        if r:
            lines.append(f"|{NAMES[k]}|{g['rank_ref']}|{r['dates']:,}|{_pair(r.get('ic'), 4)}|"
                         f"{_gain(r.get('gain_ic'), r['ic_gain_ci'], 4)}|{_pair(r.get('spread_bp'))}|")
    lines += ["", "## 分年比较", "",
              "按决策年列出 MAE 降幅（基点），后三列同时列出 IC 增量。正值有利于 A2，负值表示落后，横线表示缺少配对。", "",
              "|年份|SPY|QQQ|一级行业|科技 ETF|主题锚|", "|---|---:|---:|---:|---:|---:|"]
    years = sorted({t for g in groups.values() for m in ("error", "rank") for t in g[m].get("years", {})})
    for t in years:
        row = [t]
        for g in groups.values():
            value = _num(g["error"].get("years", {}).get(t, {}).get("gain_mae_bp"))
            if g["rank"]:
                value += " / " + _num(g["rank"]["years"].get(t, {}).get("gain_ic"), 4)
            row.append(value)
        lines.append("|" + "|".join(row) + "|")
    lines += ["", "## 方法和限制", "",
              "使用截至上一交易日的 121 根连续同源日线。沿用 T6 的 A2 32 项量价指标，其中两项均量和一项平均成交额按过去 120 日均值归一。"
              "T1 逐只拟合岭回归，一级行业用全池共享岭回归，科技用全池、主题及基金分层共享岭回归。每 20 个交易日一折，"
              "至少有 252 个标签已成熟的样本才出预测。T1 基准为当时可用的历史均值，科技基准为原预设分层模型的折外预测。", "",
              "误差先在日内等权，再按日等权。配对差采用 20 日循环区块重采样 2,000 次，少于 40 个配对日不报区间。"
              "区间仅描述已观察的2026 年前开发期历史代理，未校正多项比较。结果同时受特征、模型和覆盖影响，不能单独归因于指标。"
              "未开启正式测试，不自动择模，未验证账户、交易成本及最低可执行资金，当前无建议使用金额。", ""]
    return "\n".join(lines)


def save(dest, run, panels):
    """Write to the caller's unpublished analysis directory. Pairs are [reference, A2]."""
    groups = _evaluate(panels)
    storage.write(safe_child(dest, "summary.json"),
                  dict(run=run, order=["reference", "A2"], groups=groups,
                       coverage={k: p["coverage"] for k, p in panels.items()}))
    safe_child(dest, "report.md").write_text(_report(run, groups), encoding="utf-8")
    return {k: _short(g) for k, g in groups.items()}

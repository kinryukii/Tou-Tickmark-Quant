"""Offline browser report. All user choices filter precomputed development evidence only."""
import json
import math

from . import t3_signal_guide as guide,t3_signal_brief as brief,t3_signal_ui as ui,t3_signal_pages as pages

def small(x):
    if not isinstance(x,float):
        return x
    if not math.isfinite(x):
        raise ValueError('Nonfinite value in report')
    return float(format(x,'.10g'))


def pack(groups,meta):
    schema={}
    data={}
    for name,g in groups.items():
        z={}
        for table,rows in g.items():
            if not isinstance(rows,list):
                z[table]=rows
                continue
            if not rows:
                continue
            cols=schema.setdefault(table,list(rows[0]))
            k=set(cols)
            if any(set(row)!=k for row in rows):
                raise ValueError('Mismatched fields within '+table)
            z[table]=[[small(row[c]) for c in cols] for row in rows]
        data[name]=z
    config=dict(id=meta['evaluation'],replay=meta['reproduction'],arms=guide.VIEWS,columns=schema,
          sectors=list(guide.SECTORS),themes=guide.THEMES,groups=data,methods=brief.table(groups,brief.LABELS))
    return json.dumps(config,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c').replace(
              '>','\\u003e').replace('&','\\u0026').replace('\u2028','\\u2028').replace('\u2029','\\u2029')


def render(groups,meta):
    payload=pack(groups,meta)
    source=(START+STYLE+BODY+payload+'</script><script>\n'+ui.START+pages.PAGE+ui.END+'\n</script></body></html>')
    return source.encode('utf-8')


START="""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>T3 个股研究 · 特征、算法与科技 ETF</title>
<style>"""

STYLE="""
*{box-sizing:border-box}html{background:#f5f6f5;color:#152a35;--edge:#dee4e4;--ink:#132b39;--soft:#536875;--pos:#006a60;--neg:#a83d21;--teal:#007467;--paper:#fff}
body{margin:0;font:14px/1.65 Inter,'Segoe UI','Microsoft YaHei UI','PingFang SC',system-ui,sans-serif;font-variant-numeric:tabular-nums}
header{background:#102a37;color:#fff;border-bottom:4px solid #58c7ae}header>div,nav>div,main,footer{max-width:1600px;margin:auto;padding:0 clamp(15px,3vw,48px)}
header>div,.top,.row,.filters,.tools,.sides,.kicker{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header>div{padding-block:18px;justify-content:space-between}.brand{display:flex;align-items:center;font-size:17px;gap:12px;font-weight:650;letter-spacing:.03em}
.brand b{background:#abf1de;color:#14343d;display:inline-grid;place-items:center;width:42px;height:36px;border-radius:8px;font:800 21px/1 Inter,Arial}
header small{color:#c3dadf;letter-spacing:.04em;font-size:13px}.meta{display:flex;align-items:center;gap:16px;color:#e4eef2;font-size:13px}.lab{background:#21434d;color:#adf2dc;border:1px solid #417076;border-radius:6px;padding:3px 8px}
nav{background:#fff;border-bottom:1px solid var(--edge);position:sticky;top:0;z-index:10;box-shadow:0 2px 10px #1d415303}nav>div{display:flex;align-items:center;justify-content:space-between;gap:12px}#tabs{display:flex;gap:24px;align-self:stretch;overflow:auto;scrollbar-width:thin}
button,input,select{font:inherit;color:inherit;border:1px solid #c7d1d2;border-radius:7px;padding:7px 11px;background:white;min-height:36px;max-width:100%}
button,select,a,summary{cursor:pointer}button:hover,a:hover,select:hover{color:var(--teal);border-color:#82bdb6}a{color:var(--pos);text-decoration-thickness:1px;text-underline-offset:3px}
button:focus-visible,a:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #a88f2f;outline-offset:2px}
#tabs a{white-space:nowrap;padding:17px 0 14px;font-weight:600;color:#526673;text-decoration:none;border-bottom:3px solid transparent}
#tabs a[aria-current],#tabs a:hover{border-color:var(--pos);color:var(--pos)}#ctx{padding-block:8px}#ctx select{font-weight:600;background:#f6faf9;min-width:194px;max-width:350px}
main{min-height:75vh;padding-block:28px 44px}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,2.2vw,36px);font-weight:690;line-height:1.4;letter-spacing:-.025em;margin-block:4px 9px}
h2{font-size:19px;font-weight:660;letter-spacing:-.015em}h3{font-size:15px}p{max-width:76em}.lead{font-size:15px;line-height:1.8;color:#3d5360;max-width:84em}
.kicker{font-size:12px;letter-spacing:.12em;font-weight:bold;color:var(--pos);text-transform:uppercase}.kicker:before{content:'';width:20px;height:2px;background:#439f90}
.row{justify-content:space-between;margin-bottom:10px}.intro{margin-bottom:22px}.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px;margin:18px 0 20px}
.card,section,details.note{border-radius:12px;border:1px solid var(--edge);background:var(--paper);min-width:0}.card{display:flex;flex-direction:column;gap:5px;padding:16px 19px}
.card strong{font-weight:670;letter-spacing:-.035em;font-size:clamp(23px,2.15vw,33px);line-height:1.32;overflow-wrap:anywhere}
.card span{font-weight:600;color:#485f6b;font-size:13px}.card small,.muted,.tiny{color:var(--soft)}.tiny,small{font-size:12px}
section,details.note{padding:20px 22px;margin:16px 0}section>p,details.note>p{color:#536774;margin:5px 0 13px;max-width:84em}.split{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}.split>section{margin-block:0}
.call{background:#e7f3ef;color:#184d48;border-left:4px solid #298d7d;border-radius:2px 8px 8px 2px;padding:13px 18px;margin:14px 0}.warn{background:#fbf2dd;border-color:#ba8630;color:#684b12}
.filters{padding:12px 0 2px;gap:8px}.filters a,.act{display:inline-flex;align-items:center;border:1px solid #ccd9d8;border-radius:7px;padding:6px 12px;background:white;text-decoration:none;color:#2d4c57;font-size:13px;font-weight:560;white-space:nowrap}
.filters a.on,.act.solid{background:#1b524f;border-color:#1b524f;color:white}
.filters a:hover,.act:hover{background:#ddf3ef;color:#12584e}.tools{justify-content:space-between;margin:8px 0 9px;gap:9px}.tools input{flex:0 1 300px;width:220px;background:#fbfcfc}
.tools .tiny{flex:1}.tools button{font-size:12px;padding:5px 12px;min-height:33px}
.wrap{overflow:auto;max-height:min(72vh,790px);border:1px solid #dfe5e6;border-radius:8px;overscroll-behavior-x:contain}
table{width:100%;border-spacing:0;font-size:13px;white-space:nowrap;text-align:right}
th,td{padding:10px 12px;background:#fff;vertical-align:middle;line-height:1.55;border-bottom:1px solid #e9efef}
th{background:#f0f5f5;position:sticky;top:0;z-index:2;font-size:12px;color:#3e5963;font-weight:640}
th button{background:none;border:0;padding:0;min-height:auto;font:inherit}th button:after{content:' ↕';opacity:.42;font-size:10px}th[aria-sort=ascending] button:after{content:' ↑';opacity:1}th[aria-sort=descending] button:after{content:' ↓';opacity:1}
td:first-child,th:first-child{position:sticky;left:0;z-index:1;text-align:left;border-right:1px solid #e1e9e9;max-width:290px;white-space:normal;min-width:110px;overflow-wrap:anywhere}
th:first-child{z-index:3;white-space:nowrap}td:first-child{font-weight:600}tr:last-child td{border-bottom:none}tr:hover td{background:#f3f8f8}tr.sel td,tr.sel:hover td{background:#e3f3ee}
td.l,th.l{text-align:left}td code,.code{font:12px/1.45 'Cascadia Mono','Consolas',monospace;overflow-wrap:anywhere}td small{display:block;font-weight:400;line-height:1.35;white-space:normal;min-width:125px}td a{text-decoration:none}
.pos{color:var(--pos)}.neg{color:var(--neg)}.pill{padding:3px 7px;border-radius:5px;font-size:12px;background:#edf1f3;color:#536570}.pill.pos{background:#daf1e8;color:#055e51}.pill.neg{background:#f9e6de;color:#943915}
.axis{display:inline-block;width:86px;vertical-align:middle;height:13px;position:relative;background:linear-gradient(to right,transparent 49.5%,#a0b3b9 49.5% 50.5%,transparent 50.5%);margin-right:4px}
.axis b{position:absolute;top:3px;height:7px;border-radius:2px;background:#349b88}.axis b.minus{background:#d37354}.metric{display:inline-block;min-width:68px}.barcell{white-space:nowrap}.legend{font-size:12px;margin-top:9px;color:var(--soft)}
.foot{font-size:13px;color:var(--soft);line-height:1.8;margin:23px 0 0}footer{border-top:1px solid var(--edge);padding-block:20px 42px;color:var(--soft);font-size:12px}
summary{font-weight:650}details.note>p{margin-bottom:0}.empty{text-align:center;color:#667982;padding:18px;background:#f7f9f9;border-radius:6px}noscript{padding:25px;display:block}
.sides{justify-content:space-between}#ctx:empty{display:none}.jump{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0}.jump a{font-weight:600}
@media(max-width:1010px){nav>div{align-items:flex-start;flex-direction:column;gap:0}#ctx{padding:0 0 10px}#tabs{gap:20px}#tabs a{padding:13px 0 10px}#ctx select{padding:6px 10px;font-size:13px}section{padding:15px}.split{grid-template-columns:1fr}.meta{font-size:12px}.card{padding:13px 14px}}
@media(max-width:690px){header>div{gap:8px;padding-block:12px}header small{display:none}.cards{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.card strong{font-size:23px}.card small{line-height:1.45}.meta{gap:11px}.brand{font-size:15px}nav{position:static}.lead{font-size:14px}main{padding-top:18px}section{padding:13px 11px}th,td{padding:9px 8px}td:first-child{max-width:160px}td small{min-width:94px}.tools input{min-width:130px;flex:1 1 150px}.filters{gap:6px}.filters a{padding:6px 9px}.wrap{max-height:72vh}.tools .tiny{flex:none}h2{font-size:17px}#ctx{width:100%}#ctx select{max-width:100%}}
@media print{nav,.tools,.filters,.jump,footer{display:none!important}main{padding:0}header{background:white;color:#123}.wrap{max-height:none;overflow:visible}table{font-size:8px;white-space:normal}th,td{padding:3px}th,td:first-child{position:static}section{padding:9px}tr{break-inside:avoid}.axis{display:none}}
"""

BODY="""
</style></head><body>
<header><div><div class="brand"><b>T3</b>个股研究 <small>历史开发评估</small></div>
<div class="meta"><span>2013.08.16 — 2025.12.23</span><span class="lab">不含 2026 年数据</span></div></div></header>
<nav aria-label="研究视图"><div><div id="tabs"></div><div id="ctx"></div></div></nav>
<main id="app"><noscript>打开交互报告需启用本地 JavaScript。也可直接阅读同目录下的 report.md。</noscript></main>
<footer>完整区间已用于研究选择，未进行独立测试。计量单位为基点，概率与相关系数除外。历史结果不能视作实盘收益。当前无建议使用金额。<div id="version" class="code"></div></footer>
<script type="application/json" id="source">"""

"""Generate a competition-safe revision of the g1 three-arm report.

Source: teammate HTML report (read-only). Output: docs/三臂实验_g1_比赛严谨版.html
Rule: no numbers are invented; only wording and口径 are tightened.
"""
from pathlib import Path

SRC = Path(r"D:\xwechat_files\wxid_6f7qce3egctk12_535d\msg\file\2026-11\实验报告_g1_20261124.html")
DST = Path(r"F:\AgroLabel-AL\docs\三臂实验_g1_比赛严谨版.html")

s = SRC.read_text(encoding="utf-8")

R = []

# 1) title / version
R.append((
    '<h1>三臂标注实验 · 第一组（g1）报告</h1>',
    '<h1>三臂标注实验 · 第一组（g1）报告（比赛严谨版）</h1>',
))
R.append((
    '<p><strong>日期</strong>：2026-11-24 · <strong>版本</strong>：v2（干净数据）',
    '<p><strong>日期</strong>：2026-11-24 · <strong>版本</strong>：v2.1（比赛严谨版；仅修订口径与表述，未改动原始数字）',
))

# 2) section 0 conclusion
R.append((
    '<p>在<strong>不参考真值</strong>的条件下，预标注组（assisted）中位耗时 <strong>5.3 s</strong>，纯人工 <strong>15.5 s</strong>，\n'
    '<strong>省 66%</strong>；掩膜 IoU 相当（0.642 vs 0.607），实例 F1 更高（0.606 vs 0.295）。</p>\n'
    '<p>但必须同时说明三点限制（见 §5）：时间优势有一半来自"直接接受预标注"（4/8 张），\n'
    'F1 优势主要集中在 1 张 30 病斑的难例上，且点提示在本组<strong>没有</strong>带来可测收益。</p>',
    '<p>在<strong>不参考真值</strong>的条件下（1 张图误触 2 次已做剔除敏感性分析，方向不变），预标注组（assisted）'
    '中位耗时 <strong>5.3 s</strong>，纯人工 <strong>15.5 s</strong>。但按<strong>同图配对主口径</strong>'
    '（<code>elapsed_from_open_ms</code>），assisted 相对 manual 的中位差为 <strong>−2.91 s</strong>，'
    '且表中仅有 4/8 张配对 assisted 更快。因此<strong>不宜直接声称“省 66%”</strong>：'
    '5.3 s vs 15.5 s 是臂汇总中位数的表观比较，会放大节省幅度。</p>\n'
    '<p>质量方面：掩膜 IoU 相当（0.642 vs 0.607），micro F1 更高（0.606 vs 0.295）。'
    '三点限制必须同时说明（见 §5）：时间优势主要来自“直接接受预标注”（4/8 张），'
    'F1 优势主要集中在 1 张 30 病斑的难例上（剔除后 ΔF1 从 +0.31 收窄至 +0.07），'
    '且点提示在本组<strong>没有</strong>带来可测收益。</p>',
))

# 3) GT visibility row
R.append((
    '<td><strong>真值</strong></td>\n'
    '<td><strong>全程不可见</strong>（GT 视图关闭、类别名隐藏）</td>',
    '<td><strong>真值</strong></td>\n'
    '<td>原则上不可见（GT 视图默认关闭、类别名隐藏）；<strong>1 张图发生 2 次误触</strong>，'
    '已做剔除敏感性分析（见 §4），剔除后方向不变</td>',
))

# 4) timing primary口径
R.append((
    '<p>两者都落盘，本报告主用 <code>elapsed_ms</code>（中位），同时给出开图口径。</p>',
    '<p><strong>比赛主口径为 <code>elapsed_from_open_ms</code></strong>（打开图 → 提交，含看图判断）。'
    '<code>elapsed_ms</code>（第一个标注动作 → 提交）仅作辅助口径。'
    '§3.1 臂汇总中位/均值耗时为 <code>elapsed_ms</code>；§3.2 配对表的“Δ开图耗时”为主口径结果。</p>',
))

# 5) paired table blockquote
R.append((
    '<p>负值 = 前者更省时间。assisted 相对 manual 中位省 2.95 s（但只有 4/8 张更快，\n'
    '因为 3 张图 assisted 反而更慢，见 §3.4）。</p>',
    '<p>负值 = 前者更省时间。<strong>主口径（<code>elapsed_from_open_ms</code>）：assisted 相对 manual '
    '配对中位省 2.91 s</strong>；辅助口径（<code>elapsed_ms</code>）为 −2.95 s，两者方向一致。'
    '但表中“更快对数”仅为 4/8，说明节省并非普遍现象。<strong>复核提示</strong>：按 §3.3 逐图耗时复算，'
    'assisted−manual 为 5/8、assisted−noprompt 为 4/8、manual−noprompt 为 1/8，与表中 4/8、2/8、2/8 '
    '不一致；该项已标记为待回原始数据复核，比赛材料中暂不引用“更快对数”。</p>',
))

# 6) insert revision note before section 5
anchor = '<h2>5. 局限</h2>'
note = (
    '<h2>4.1 比赛严谨版修订记录</h2>\n'
    '<ul>\n'
    '<li><strong>计时主口径</strong>：统一为 <code>elapsed_from_open_ms</code>；<code>elapsed_ms</code> 降为辅助口径。原始数字未改。</li>\n'
    '<li><strong>结论表述</strong>：“省 66%”改为“臂汇总表观中位数 5.3 s vs 15.5 s；同图配对主口径 −2.91 s”。</li>\n'
    '<li><strong>真值可见性</strong>：原“全程不可见”改为“除 1 张图 2 次误触外不可见”，与 §4 一致。</li>\n'
    '<li><strong>配对计数</strong>：表中“更快对数”与 §3.3 逐图耗时复算不一致，已标记待复核，比赛材料不引用该列。</li>\n'
    '<li><strong>点提示</strong>：本组证据为阴性（assisted 0.606 vs noprompt 0.614，ΔF1 中位 0.000），不得表述为“点提示带来增益”。</li>\n'
    '</ul>\n'
    '<hr>\n'
)
assert s.count(anchor) == 1, s.count(anchor)
s = s.replace(anchor, note + anchor)

for old, new in R:
    c = s.count(old)
    assert c == 1, (old[:60], c)
    s = s.replace(old, new)

DST.parent.mkdir(parents=True, exist_ok=True)
DST.write_text(s, encoding="utf-8")
print(f"written: {DST} ({len(s)} chars)")

"""Against deployed clockproof, with identical V3 order proof and economics."""
from types import SimpleNamespace
from . import t4_v3_clockproofcheck as template,t4_v3_rowindex as index
from .t4_research_ten_hooks import temporary
ROUND=74
FREE=1650
MODULES=['t4_v3_rowindex','t4_v3_clockproofcheck',*template.MODULES]
def design():
    return dict(parent=template.design(),binary=index.binary()[1]['files'],
        hypothesis='Build a single row-local launch lookup, skip the dense stock-day by minute table and directly return the ten observed quantities to the relevant strategies.')
def worker(fast):
    index.lib()
    op=index.replay if fast else index.ORIGINAL
    def invoke(raw,width,slots,qty,side,_):
        return op(raw,width,slots,qty,side,True)
    with temporary(template,'clock',SimpleNamespace(replay=invoke)):
        return template.worker(fast)

"""Repeat #72 with identical order streams and a fused byte-exact codec."""
from . import t4_v3_packpanelcheck as reference,t4_v3_strips as strips
from .t4_research_ten_hooks import temporary
ROUND=73
FREE=reference.FREE
MODULES=['t4_v3_strips','t4_v3_packpanelcheck',*reference.MODULES]
def design():
    return dict(original=reference.design(),binary=strips.binary()[1]['files'],
         hypothesis='Read three scenarios together, use masks for equal clocks and expand one panel only when tail costs are needed. Avoid three compression passes, general dictionaries and time-order copies.')
def worker(fast):
    strips.lib()
    with temporary(reference,'pack',strips):
        return reference.worker(fast)

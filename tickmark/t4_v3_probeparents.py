"""Measure V3 candidate costs with the exact same sealed intraday teacher as Engine.process."""
from contextlib import ExitStack,contextmanager
from . import t4_v3 as v,t4_v3_classic as classic,t4_v3_store as disk,t4_wide_candidates as candidates
from .t4_research_ten_hooks import temporary

@contextmanager
def parent(label):
    original=classic.Engine
    register=v.register
    with ExitStack() as stack:
        teacher=stack.enter_context(disk.open_release(label,'intraday'))
        class TeacherBound(original):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                if self.bk.label!=label or self.group!='candidates':
                    raise ValueError('Expected V3 candidate family')
                self.teacher=teacher
                stack.enter_context(temporary(candidates,'source',self.parent))
        def identified(stage,modules=(),**kw):
            if stage=='concurrent speed test on committed V3 fold':
                modules=[*modules,'t4_v3_probeparents']
                kw.update(parent=[teacher.key,teacher.last])
            return register(stage,modules,**kw)
        with temporary(v,'register',identified),temporary(classic,'Engine',TeacherBound):
            yield

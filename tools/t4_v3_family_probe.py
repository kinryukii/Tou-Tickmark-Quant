"""Run the existing full-fold speed comparison in four isolated single-thread workers."""
from argparse import ArgumentParser
import sys,subprocess,os
from tickmark import t4_v3 as v,t4_v3_pressure as pressure

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('experiment',type=int)
    p.add_argument('phase')
    p.add_argument('label')
    p.add_argument('fold',type=int)
    p.add_argument('--seq',choices=('0110','1001','1','0'),default='0110')
    a=p.parse_args()
    meter=v.JobMeter()
    for mode in a.seq:
        pressure.headroom(meter,1640)
        args=[sys.executable,'-B','-u','-m','tickmark.t4_v3_probe',a.label,a.phase,str(a.fold),
             '--experiment',str(a.experiment),'--mode',mode]
        subprocess.run(args,check=True,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 0)

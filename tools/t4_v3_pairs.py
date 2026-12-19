"""Finite, one-at-a-time benchmarks. Give RAM back under pressure instead of starting a pair."""
import subprocess,sys,os
from tickmark import t4_v3 as v,t4_v3_pressure as pressure
def compare(jobs):
    meter=v.JobMeter()
    for argspec in jobs:
        name,_,seq=argspec.partition(':')
        exp=int(name)
        seq=seq or '1001'
        if seq not in ('1001','0110','01','10','0','1'):
            raise ValueError('Unrecognized measurement order')
        for flag in seq:
            pressure.headroom(meter,1900)
            args=[sys.executable,'-B','-u','-m','tickmark.t4_v3_probe','XLK','backward','0',
                  '--experiment',str(exp),'--mode',flag]
            subprocess.run(args,check=True,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 0)
if __name__=='__main__':
    compare(sys.argv[1:])

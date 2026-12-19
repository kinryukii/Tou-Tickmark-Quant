"""Paired time/CPU/commit test with fresh interpreters. No model or order file writes by the probes."""
from argparse import ArgumentParser
import subprocess,sys
def run(label,k,fold,n,seq):
    if seq not in ('0110','1001','01','10','1','0'):
        raise ValueError('Invalid pairing')
    for m in seq:
        subprocess.run([sys.executable,'-B','-u','-m','tickmark.t4_v3_probe',label,k,str(fold),'--experiment',str(n),'--mode',m],check=True)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('label')
    p.add_argument('method')
    p.add_argument('fold',type=int)
    p.add_argument('n',type=int)
    p.add_argument('sequence',nargs='?',default='0110')
    a=p.parse_args()
    run(a.label,a.method,a.fold,a.n,a.sequence)

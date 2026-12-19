"""Warm identical CPU kernels on both sides before timing a closed candidate fold."""
import sys,subprocess
from tickmark import t4_v3 as v,t4_v3_pressure as pressure,t4_v3_rollout as registry,storage
from tickmark.t4_research_ten_hooks import temporary

def run(n,phase,label,fold):
    if phase!='candidates':
        raise ValueError('R2 candidate profile only')
    meter=v.JobMeter()
    for mode in ((0,1,1,0) if int(n) else (0,)):
        pressure.headroom(meter,1850)
        subprocess.run([sys.executable,'-B','-u','-m','tools.t4_v3_candidate_probe',
            n,phase,label,fold,str(mode)],check=True)

def worker(n,phase,label,fold,mode):
    from tickmark import t4_v3_probeparents as teacher,t4_v3_probe as probe,t4_candidate_sequence as seq
    import torch
    if torch.get_num_threads()!=1:
        raise ValueError('Different starting CPU pool')
    with seq._torch_cpu(),torch.random.fork_rng(devices=[]):
        torch.manual_seed(seq._TCN['seed'])
        net=seq._network(torch,3,8)
        opt=torch.optim.Adam(net.parameters())
        z=net[0](torch.ones((256,3,30)))[:,:,-1]
        net[1](torch.cat([z,torch.ones((256,8))],dim=1)).sum().backward()
        opt.step()
        del opt,z,net
    with teacher.parent(label):
        if int(n):
            exp=registry.module(n)
            with temporary(exp,'GOAL',exp.GOAL+' Warm candidates '+storage.file_hash(__file__)):
                if registry.published(phase).is_file():
                    from tools.t4_v3_aligned_probe import worker as aligned
                    aligned(n,phase,label,fold,mode)
                else:
                    probe.probe(label,phase,int(fold),int(n),int(mode),False)
        else:
            probe.probe(label,phase,int(fold),0,0,True)

if __name__=='__main__':
    (worker if len(sys.argv)==6 else run)(*sys.argv[1:])

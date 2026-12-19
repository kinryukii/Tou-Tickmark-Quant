"""Evaluate only the ancestors of the last R2 TCN decision during full-block inference."""
from contextlib import contextmanager
import numpy as np
from . import t4_candidate_sequence as seq
from .t4_research_ten_hooks import temporary

PHASES=('candidates',)
GOAL='On full CPU inference minibatches compute the 15, 7, 3 and 1 causal outputs that can affect the last state. Leave all training and partial minibatch paths alone.'

def compact(torch,network,sequence):
    v=torch.nn.functional.pad(torch.from_numpy(sequence).transpose(1,2),(1,0))
    for j in (1,4,7,10):
        m=network[0][j]
        v=torch.relu(torch.nn.functional.conv1d(v,m.weight,m.bias,stride=2))
    return v[:,:,0]

@contextmanager
def enable(k):
    import torch
    if (k not in PHASES or torch.__version__.split('+')[0]!='2.13.0'
        or seq._TCN['kernel']!=3 or tuple(seq._TCN['dilations'])!=(1,2,4,8) or seq._TCN['channels']!=4):
        raise ValueError('Review candidate TCN dimensions')
    original=seq._forward
    counts=dict(rows=0,original=0)
    def forward(torch,network,sequence,state):
        if (torch.is_inference_mode_enabled() and not network.training and torch.backends.mkldnn.enabled
            and 256<=len(sequence)<=2048 and len(sequence)%256==0 and sequence.shape[1:]==(30,3)
            and sequence.dtype==np.float32 and sequence.flags.c_contiguous):
            counts['rows']+=len(sequence)
            out=compact(torch,network,sequence)
            return network[1](torch.cat((out,torch.from_numpy(state)),dim=1)).squeeze(1)
        counts['original']+=1
        return original(torch,network,sequence,state)
    with temporary(seq,'_forward',forward):
        yield counts

"""Preserve the dilated TCN with one zero insertion and one gradient gather."""
from contextlib import contextmanager
from . import t4_research_sequence as seq
from .t4_research_ten_hooks import temporary

GOAL='Apply ReLU at the six consumed positions, scatter once, and return only the six used gradients. Keep the original dilated temporal convolution and all parameter reductions.'
PHASES=('densesequence','densepairedseq','sequence','pairedseq')

@contextmanager
def enable(phase):
    import torch
    if phase not in PHASES or torch.__version__.split('+')[0]!='2.13.0':
        raise ValueError('Expected pinned CPU convolution')
    counts=dict(packed=0,backwards=0,fallback=0)
    original=seq._network
    class Insert(torch.autograd.Function):
        @staticmethod
        def forward(ctx,z):
            y=z.new_zeros((len(z),8,26))
            y[:,:,::5]=z
            return y
        @staticmethod
        def backward(ctx,grad):
            counts['backwards']+=1
            return grad[:,:,::5].contiguous()
    def make(name,width):
        net=original(name,width)
        if name!='tcn':
            return net
        a,b=net.local,net.temporal
        if (a.weight.shape!=(8,5,5) or b.weight.shape!=(8,8,6) or b.dilation!=(5,) or a.dilation!=(1,)
                or any(m.padding!=(0,) or m.stride!=(1,) or m.groups!=1 for m in (a,b)) or seq.WINDOW!=30):
            raise ValueError('Unexpected architecture')
        base=net.forward
        def forward(static,candles):
            if (not net.training or not torch.is_grad_enabled() or candles.device.type!='cpu'
                    or candles.dtype!=torch.float32 or candles.shape[1:]!=(30,5) or not candles.is_contiguous()
                    or candles.requires_grad or not 16<=len(candles)<=seq.MINIBATCH or not torch.backends.mkldnn.enabled):
                counts['fallback']+=1
                return base(static,candles)
            counts['packed']+=len(candles)
            local=torch.nn.functional.conv1d(candles.transpose(1,2),a.weight,a.bias,stride=5)
            h=Insert.apply(torch.relu(local))
            z=torch.relu(b(h)).squeeze(-1)
            return net.output(torch.cat((static,z),dim=1))
        net.forward=forward
        return net
    with temporary(seq,'_network',make):
        yield counts

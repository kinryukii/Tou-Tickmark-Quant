"""Compact the six surviving convolution positions only for CPU inference."""
from contextlib import contextmanager
from . import t4_research_sequence as seq
from .t4_research_ten_hooks import temporary

PHASES=('densesequence','sequence','pairedseq','densepairedseq')
GOAL='For inference only: evaluate exactly six five-bar local outputs, then one contiguous temporal convolution. Preserve training and the original parameter reduction order.'

@contextmanager
def enable(phase):
    import torch
    if phase not in PHASES or torch.__version__.split('+')[0]!='2.13.0':
        raise ValueError('Unsupported TCN')
    counts=dict(predicted=0,fallback=0)
    original=seq._network
    def factory(name,width):
        model=original(name,width)
        if name!='tcn':
            return model
        a,b=model.local,model.temporal
        if (a.weight.shape!=(8,5,5) or b.weight.shape!=(8,8,6) or b.dilation!=(5,) or a.dilation!=(1,)
            or any(m.padding!=(0,) or m.stride!=(1,) or m.groups!=1 for m in (a,b)) or seq.WINDOW!=30):
            raise ValueError('Changed TCN')
        base=model.forward
        conv=torch.nn.functional.conv1d
        def forward(static,candles):
            if (model.training or not torch.is_inference_mode_enabled() or candles.device.type!='cpu'
                or candles.dtype!=torch.float32 or candles.shape[1:]!=(30,5) or not candles.is_contiguous()
                or not 16<=len(candles)<=seq.MINIBATCH or not torch.backends.mkldnn.enabled):
                counts['fallback']+=1
                return base(static,candles)
            h=torch.relu(conv(candles.transpose(1,2),a.weight,a.bias,stride=5))
            z=torch.relu(conv(h,b.weight,b.bias)).squeeze(-1)
            counts['predicted']+=len(candles)
            return model.output(torch.cat((static,z),dim=1))
        model.forward=forward
        return model
    with temporary(seq,'_network',factory):
        yield counts

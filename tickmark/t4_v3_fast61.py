"""T4 CPU TCN. Keep the original dilation, its backward reduction and the saved state layout."""
from contextlib import contextmanager
from . import t4_research_sequence as seq
from .t4_research_ten_hooks import temporary

GOAL='Compute the six local convolution positions used by the unchanged dilated layer. Preserve time, shape and loss reduction.'
PHASES=('sequence','densesequence','pairedseq','densepairedseq')

@contextmanager
def enable(phase):
    import torch
    if phase not in PHASES or torch.__version__.split('+')[0]!='2.13.0':
        raise ValueError('Revalidate the CPU TCN kernels')
    counts=dict(reduced=0,fallback=0)
    original=seq._network
    def make(name,width):
        net=original(name,width)
        if name!='tcn':
            return net
        local=net.local
        end=net.temporal
        signature=lambda m:(m.in_channels,m.out_channels,m.kernel_size,m.stride,m.dilation,m.padding,m.groups)
        if (seq.WINDOW!=30 or signature(local)!=(5,8,(5,),(1,),(1,),(0,),1)
            or signature(end)!=(8,8,(6,),(1,),(5,),(0,),1)):
            raise ValueError('Unexpected receptive field')
        direct=local.forward
        def local_six(x):
            # The second layer reads 0,5,10,15,20,25 only. Keep it unmodified:
            # changing its dilation would change the gradient accumulation order.
            if (x.ndim!=3 or x.shape[1:]!=(5,30) or len(x)<16 or len(x)>seq.MINIBATCH
                or x.dtype!=torch.float32 or x.device.type!='cpu' or x.requires_grad
                or not x.transpose(1,2).is_contiguous() or not torch.backends.mkldnn.enabled):
                counts['fallback']+=1
                return direct(x)
            counts['reduced']+=len(x)
            z=torch.nn.functional.conv1d(x,local.weight,local.bias,stride=5)
            result=z.new_zeros((len(x),8,26))
            result[:,:,::5]=z
            return result
        local.forward=local_six
        return net
    with temporary(seq,'_network',make):
        yield counts

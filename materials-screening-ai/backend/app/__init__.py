# MatScreen AI Backend Package

# PyTorch 2.16 removed torch.jit.script/trace from the torch.jit namespace, but
# torch_geometric 2.8.1 still calls them at import time. Restore the aliases
# before any backend service imports torch_geometric.
import torch as _torch

if not hasattr(_torch.jit, "script"):
    from torch.jit._script import script as _script

    _torch.jit.script = _script
if not hasattr(_torch.jit, "trace"):
    from torch.jit._trace import trace as _trace

    _torch.jit.trace = _trace

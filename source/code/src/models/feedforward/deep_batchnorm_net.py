import torch

class BatchNorm(torch.nn.Module):
    """Normalize every channel to mean 0 and standard deviation 1.

    In training, the mean and the (biased) variance of the batch normalize
    the signal, and ``running_mean`` and ``running_var`` keep their
    exponential moving averages: ``running <- beta * running + (1 - beta) *
    batch``. In evaluation, the running averages are used instead:
    ``(signal - running_mean) / (sqrt(running_var) + eps)``.
    """

    def __init__(self, beta=0.90, eps=1.0e-4):
        super().__init__()
        self.beta = beta
        self.eps = eps
        self.register_buffer('running_mean', None)
        self.register_buffer('running_var', None)

    def _init_stats(self, signal):
        shape = [1, signal.shape[1]] + [1] * (signal.ndim - 2)
        self.running_mean = torch.zeros(shape, dtype=signal.dtype, device=signal.device)
        self.running_var = torch.ones(shape, dtype=signal.dtype, device=signal.device)

    def _check_stats(self, signal):
        return (
            self.running_mean is not None
            and self.running_mean.device == signal.device
            and self.running_mean.dtype == signal.dtype
            and self.running_mean.ndim == signal.ndim
            and self.running_mean.shape[1] == signal.shape[1]
        )

    def forward(self, x):
        if not self._check_stats(x):
            self._init_stats(x)
        if self.training:
            dims = (0, *range(2, x.ndim))
            mean = x.mean(dim=dims, keepdim=True)
            var = (x - mean).square().mean(dim=dims, keepdim=True)
            with torch.no_grad():
                self.running_mean.mul_(self.beta).add_(mean, alpha=1 - self.beta)
                self.running_var.mul_(self.beta).add_(var, alpha=1 - self.beta)
        else:
            mean, var = self.running_mean, self.running_var
        return (x - mean) / (var.sqrt() + self.eps)


class Residual(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        return x + self.module(x)


class Bottleneck(torch.nn.Module):
    def __init__(
        self, in_channels, prenormalization=torch.nn.Identity,
        postnormalization=torch.nn.Identity, activation=torch.nn.ReLU,
        compression=1, **kwargs,
    ):
        super().__init__()
        mid = in_channels // compression
        self.block = torch.nn.Sequential(
            prenormalization(), torch.nn.Linear(in_channels, mid, **kwargs),
            postnormalization(), activation(),
            prenormalization(), torch.nn.Linear(mid, in_channels, **kwargs),
            postnormalization(),
        )

    def forward(self, x):
        return self.block(x)


class DeepFullyConnectedNet(torch.nn.Module):
    def __init__(
        self, block=lambda n: torch.nn.Linear(n, n),
        dim_input=784, dim_embed=128, dim_output=10, n_blocks=3,
    ):
        super().__init__()
        self.encoder = torch.nn.Linear(dim_input, dim_output)
        self.encoder = torch.nn.Sequential(torch.nn.Linear(dim_input, dim_embed))
        self.blocks = torch.nn.Sequential(*(block(dim_embed) for _ in range(n_blocks)))
        self.decoder = torch.nn.Linear(dim_embed, dim_output)

    def __forward_kernel(self, x):
        return self.decoder(self.blocks(self.encoder(x.flatten(1))))

    def forward(self, batch):
        batch['signals'] = {'output': self.__forward_kernel(batch['data']['image'])}
        self.postprocessing(batch)
        return batch

    def postprocessing(self, batch):
        logits = batch['signals']['output']
        batch['postprocessed'] = {'class': logits.argmax(dim=1)}

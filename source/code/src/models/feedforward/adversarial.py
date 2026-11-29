import torch
from torch import nn


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, signal, strength):
        ctx.strength = strength
        return signal.view_as(signal)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.strength * grad_output, None


class GradientReversalLayer(torch.nn.Module):
    def __init__(self, strength=1.0):
        super().__init__()
        self.strength = float(strength)

    def forward(self, signal):
        return GradientReversalFunction.apply(signal, self.strength)


class GAN(nn.Module):
    def __init__(
        self, channels, gradient_reversal_strength=1.0,
        activation=lambda: nn.LeakyReLU(negative_slope=0.5),
    ):
        super().__init__()

        def layers(dims):
            out = []
            for i, (a, b) in enumerate(zip(dims, dims[1:])):
                if i:
                    out.append(activation())
                out.append(nn.Linear(a, b))
            return out

        self.generator_discriminator_bridge = GradientReversalLayer(gradient_reversal_strength)
        self.gradient_reversal = self.generator_discriminator_bridge
        self.generator = nn.Sequential(*layers(channels), nn.Tanh())
        self.discriminator = nn.Sequential(*layers(channels[::-1]))
        self.classifier = nn.Linear(channels[0], 1)

    def discriminate(self, x):
        return self.classifier(self.discriminator(x.flatten(1))).flatten()

    def forward(self, batch):
        data = batch['data']
        fake = self.generator(data['noise'])
        x = self.gradient_reversal(fake)
        real = data.get('real', data.get('image'))
        if real is not None:
            x = torch.cat((x, real.flatten(1)))

        logits = self.discriminate(x)
        scores = {'discriminator': logits, 'fake': logits[:len(fake)]}
        if real is not None:
            scores['real'] = logits[len(fake):]

        batch['signals'] = {'generated': fake}
        batch['postprocessed'] = {}
        for name, val in scores.items():
            batch['signals'][name + '_logits'] = val
            batch['signals'][name + '_scores'] = val
            batch['postprocessed'][name + '_score'] = val
            batch['postprocessed'][name + '_probability'] = val.sigmoid()
        return batch

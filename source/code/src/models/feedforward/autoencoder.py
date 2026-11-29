from torch import nn


class Autoencoder(nn.Module):
    def __init__(self, channels, activation=nn.ReLU):
        super().__init__()

        def stack(dims):
            layers = []
            for i, (a, b) in enumerate(zip(dims, dims[1:])):
                if i:
                    layers.append(activation())
                layers.append(nn.Linear(a, b))
            return nn.Sequential(*layers)

        self.encoder = stack(channels)
        self.decoder = stack(channels[::-1])

    def __forward_kernel(self, x):
        z = self.encoder(x.flatten(1))
        return self.decoder(z).reshape_as(x)

    def forward(self, batch):
        x = batch['data']['image']
        batch.setdefault('signals', {})['reconstruction'] = self.__forward_kernel(x)
        return batch

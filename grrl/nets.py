"""Modification 2, second half: the auxiliary contact-prediction loss.

Adding force features to the observation (envs.ContactForceObservation) gives the
policy the information. It does not make the policy *use* it -- with a dense
shaping reward, gradient descent has little pressure to model contact when it can
ride the distance term instead.

So the encoder is also trained to predict next-step contact magnitude from the
current observation. That is a forward-prediction task, not an autoencoding one:
the answer is not present in the input, so the encoder has to represent something
about how the peg is about to touch the hole. The auxiliary head is discarded at
evaluation time; only the shaped representation remains.

Stable-Baselines3 has no hook for adding a term to SAC's loss, so the auxiliary
step is taken separately against the same replay buffer, updating the shared
encoder. That is a deliberate simplification and is stated as such in the report:
the auxiliary gradient and the RL gradient are interleaved rather than summed.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ContactAuxExtractor(BaseFeaturesExtractor):
    """Shared encoder with a detachable next-contact prediction head."""

    def __init__(self, observation_space, features_dim: int = 256,
                 hidden: int = 256):
        super().__init__(observation_space, features_dim)
        n_in = int(observation_space.shape[0])
        self.encoder = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(),
            nn.Linear(hidden, features_dim), nn.ReLU(),
        )
        # predicts a single scalar: the contact-force magnitude one step ahead
        self.aux_head = nn.Sequential(
            nn.Linear(features_dim, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # MetaWorld declares a float64 observation space, so SB3 hands float64
        # tensors to a custom extractor while the layers are float32.
        return self.encoder(observations.float())

    def aux_predict(self, observations: torch.Tensor) -> torch.Tensor:
        return self.aux_head(self.forward(observations)).squeeze(-1)


class AuxContactCallback(BaseCallback):
    """Interleave auxiliary gradient steps with SAC's own updates.

    The target is the last observation dimension of the *next* state, which
    ContactForceObservation defines as total contact-force magnitude.
    """

    def __init__(self, weight: float = 0.1, batch_size: int = 256,
                 every: int = 2, lr: float = 3e-4, verbose: int = 0):
        super().__init__(verbose)
        self.weight = weight
        self.batch_size = batch_size
        self.every = every
        self.lr = lr
        self._opt: torch.optim.Optimizer | None = None
        self._losses: list[float] = []

    def _extractor(self) -> ContactAuxExtractor | None:
        fx = getattr(self.model.policy, "actor", None)
        fx = getattr(fx, "features_extractor", None)
        return fx if isinstance(fx, ContactAuxExtractor) else None

    def _on_training_start(self) -> None:
        fx = self._extractor()
        if fx is None:
            raise RuntimeError("AuxContactCallback needs ContactAuxExtractor; "
                               "pass policy_kwargs=dict(features_extractor_class=...)")
        self._opt = torch.optim.Adam(fx.parameters(), lr=self.lr)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every != 0:
            return True
        buf = self.model.replay_buffer
        if buf.pos < self.batch_size and not buf.full:
            return True
        fx = self._extractor()
        batch = buf.sample(self.batch_size, env=self.model._vec_normalize_env)
        target = batch.next_observations[:, -1].float()  # contact magnitude next step
        pred = fx.aux_predict(batch.observations)
        loss = self.weight * nn.functional.mse_loss(pred, target)
        self._opt.zero_grad()
        loss.backward()
        self._opt.step()
        self._losses.append(float(loss.detach()))
        if len(self._losses) % 200 == 0:
            self.logger.record("aux/contact_loss",
                               sum(self._losses[-200:]) / 200)
        return True

"""A policy that is left/right symmetric by construction.

Every call runs the network twice, on the observation and on its mirror image (left and right
swapped), and averages the two answers after swapping the mirrored answer's legs back. So whatever
it does with a left leg, it does with the right leg in the mirrored situation; it can't learn a limp.

Mirroring the observation (layout in env.QuadEnv._obs):
    gravity      y flips (tilted left <-> tilted right)
    body rate    x and z flip (rolling and turning reverse; pitching doesn't)
    joints       FL <-> FR and RL <-> RR; coxa + is outward on both sides, so no signs change
    gait clock   half a cycle on: a mirrored trot (or walk) has its leg pairs swapped
    last action  legs swapped like the joints
"""

import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

LEGS = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])      # FL FR RL RR, 3 joints each -> swapped
OBS_PERM = np.concatenate([[0, 1, 2, 3, 4, 5], 6 + LEGS, 18 + LEGS, [30, 31], 32 + LEGS])
OBS_SIGN = np.ones(44, np.float32)
OBS_SIGN[[1, 3, 5, 30, 31]] = -1                              # gravity y, roll and yaw rate, clock


class MirrorPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("obs_perm", torch.as_tensor(OBS_PERM), persistent=False)
        self.register_buffer("obs_sign", torch.as_tensor(OBS_SIGN), persistent=False)
        self.register_buffer("legs", torch.as_tensor(LEGS), persistent=False)

    def _heads(self, obs):
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features)
        return self.action_net(latent_pi), self.value_net(latent_vf)

    def _symmetric(self, obs):
        obs = obs.float()
        mean, value = self._heads(obs)
        mean_m, value_m = self._heads(obs[:, self.obs_perm] * self.obs_sign)
        mean = (mean + mean_m[:, self.legs]) / 2
        log_std = (self.log_std + self.log_std[self.legs]) / 2
        return self.action_dist.proba_distribution(mean, log_std), (value + value_m) / 2

    def forward(self, obs, deterministic=False):
        dist, value = self._symmetric(obs)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, value, dist.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        dist, value = self._symmetric(obs)
        return value, dist.log_prob(actions), dist.entropy()

    def get_distribution(self, obs):
        return self._symmetric(obs)[0]

    def predict_values(self, obs):
        return self._symmetric(obs)[1]

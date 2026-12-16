import numpy as np
import torch
import torch.nn as nn


class IWMDynamics(nn.Module):
    """
    Incremental World Model (IWM) based on first-order Taylor expansion.

    Given the previous operating point (s_{t-1}, a_{t-1}), the model predicts
    the next state increment via learned system matrices:

        delta_s_{t+1} = A_theta(s_{t-1}, a_{t-1}) @ delta_s_t
                      + B_theta(s_{t-1}, a_{t-1}) @ delta_a_t

    where delta_s_t = s_t - s_{t-1} and delta_a_t = a_t - a_{t-1}.
    """

    def __init__(self, obs_dim, action_dim, hidden_dim=512, device="cuda:0"):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device

        ab_input_dim = obs_dim + action_dim
        ab_output_dim = obs_dim * obs_dim + obs_dim * action_dim
        self.ab_net = nn.Sequential(
            nn.Linear(ab_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, ab_output_dim),
        )

        self.reward_net = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

        self.register_parameter(
            "obs_mu", nn.Parameter(torch.zeros(obs_dim), requires_grad=False))
        self.register_parameter(
            "obs_std", nn.Parameter(torch.ones(obs_dim), requires_grad=False))
        self.register_parameter(
            "act_mu", nn.Parameter(torch.zeros(action_dim), requires_grad=False))
        self.register_parameter(
            "act_std", nn.Parameter(torch.ones(action_dim), requires_grad=False))
        self.register_parameter(
            "da_std", nn.Parameter(torch.ones(action_dim), requires_grad=False))
        self.register_parameter(
            "rew_mu", nn.Parameter(torch.zeros(1), requires_grad=False))
        self.register_parameter(
            "rew_std", nn.Parameter(torch.ones(1), requires_grad=False))

        self.to(self.device)

    def set_mu_std(self, obs_mu, obs_std, act_mu, act_std,
                   rew_mu=None, rew_std=None, da_std=None):
        self.obs_mu.data = torch.as_tensor(
            obs_mu, dtype=torch.float32, device=self.device)
        self.obs_std.data = torch.as_tensor(
            obs_std, dtype=torch.float32, device=self.device)
        self.act_mu.data = torch.as_tensor(
            act_mu, dtype=torch.float32, device=self.device)
        self.act_std.data = torch.as_tensor(
            act_std, dtype=torch.float32, device=self.device)
        if rew_mu is not None:
            self.rew_mu.data = torch.as_tensor(
                rew_mu, dtype=torch.float32, device=self.device).reshape(1)
        if rew_std is not None:
            self.rew_std.data = torch.as_tensor(
                rew_std, dtype=torch.float32, device=self.device).reshape(1)
        if da_std is not None:
            self.da_std.data = torch.as_tensor(
                da_std, dtype=torch.float32, device=self.device)

    def forward(self, prev_obs, prev_action, obs, delta_action, action):
        """
        Args:
            prev_obs:      (B, obs_dim) s_{t-1}  (previous operating point state)
            prev_action:   (B, act_dim) a_{t-1}  (previous operating point action)
            obs:           (B, obs_dim) s_t       (current state, may be predicted)
            delta_action:  (B, act_dim) delta_a_t = a_t - a_{t-1}
            action:        (B, act_dim) a_t       (current action, for reward)
        Returns:
            delta_s_norm:      (B, obs_dim) predicted delta_s_{t+1} in normalized space
            reward_norm_pred:  (B, 1)       predicted reward in normalized space
        """
        prev_obs_norm = (prev_obs - self.obs_mu) / self.obs_std
        prev_act_norm = (prev_action - self.act_mu) / self.act_std

        delta_s_norm = (obs - prev_obs) / self.obs_std
        da_norm = delta_action / self.da_std

        ab_out = self.ab_net(torch.cat([prev_obs_norm, prev_act_norm], dim=-1))
        n, m = self.obs_dim, self.action_dim
        A = ab_out[:, :n * n].view(-1, n, n)
        B = ab_out[:, n * n:].view(-1, n, m)

        delta_s_next_norm = (
            torch.bmm(A, delta_s_norm.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(B, da_norm.unsqueeze(-1)).squeeze(-1)
        )

        obs_norm = (obs - self.obs_mu) / self.obs_std
        act_norm = (action - self.act_mu) / self.act_std
        reward_norm_pred = self.reward_net(
            torch.cat([obs_norm, act_norm], dim=-1))

        return delta_s_next_norm, reward_norm_pred

    @torch.no_grad()
    def step(self, prev_obs, prev_action, obs, delta_action, action):
        """
        Single-step prediction for rollouts.

        Args:
            prev_obs:     (B, obs_dim) numpy or tensor — s_{t-1}
            prev_action:  (B, act_dim) numpy or tensor — a_{t-1}
            obs:          (B, obs_dim) numpy or tensor — s_t
            delta_action: (B, act_dim) numpy or tensor — a_t - a_{t-1}
            action:       (B, act_dim) numpy or tensor — a_t
        Returns:
            next_obs: (B, obs_dim) numpy array
            reward:   (B, 1)       numpy array
        """
        _prev_obs = torch.as_tensor(prev_obs, dtype=torch.float32,
                                    device=self.device)
        _prev_act = torch.as_tensor(prev_action, dtype=torch.float32,
                                    device=self.device)
        _obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        _da = torch.as_tensor(delta_action, dtype=torch.float32,
                              device=self.device)
        _act = torch.as_tensor(action, dtype=torch.float32,
                               device=self.device)

        delta_s_norm, reward_norm = self.forward(
            _prev_obs, _prev_act, _obs, _da, _act)

        delta_s_norm = torch.clamp(delta_s_norm, -5.0, 5.0)
        delta_s = delta_s_norm * self.obs_std
        next_obs = _obs + delta_s

        reward = reward_norm * self.rew_std + self.rew_mu

        return next_obs.cpu().numpy(), reward.cpu().numpy()

    @torch.no_grad()
    def dstep(self, prev_obs, prev_action, obs, delta_action, action):
        """Deterministic step (same as step for this deterministic model)."""
        return self.step(prev_obs, prev_action, obs, delta_action, action)

import torch
from torch import nn

from networks import BlockLinear
from tools import rpad, weight_init_


class Deter(nn.Module):
    def __init__(self, deter, stoch, act_dim, hidden, blocks, dynlayers, act="SiLU"):
        super().__init__()
        self.blocks = int(blocks)
        self.dynlayers = int(dynlayers)
        act = getattr(torch.nn, act)
        self._dyn_in0 = nn.Sequential(
            nn.Linear(deter, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32), act()
        )
        self._dyn_in1 = nn.Sequential(
            nn.Linear(stoch, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32), act()
        )
        self._dyn_in2 = nn.Sequential(
            nn.Linear(act_dim, hidden, bias=True), nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32), act()
        )
        self._dyn_hid = nn.Sequential()
        in_ch = (3 * hidden + deter // self.blocks) * self.blocks
        for i in range(self.dynlayers):
            self._dyn_hid.add_module(f"dyn_hid_{i}", BlockLinear(in_ch, deter, self.blocks))
            self._dyn_hid.add_module(f"norm_{i}", nn.RMSNorm(deter, eps=1e-04, dtype=torch.float32))
            self._dyn_hid.add_module(f"act_{i}", act())
            in_ch = deter
        self._dyn_gru = BlockLinear(in_ch, 3 * deter, self.blocks)
        self.flat2group = lambda x: x.reshape(*x.shape[:-1], self.blocks, -1)
        self.group2flat = lambda x: x.reshape(*x.shape[:-2], -1)

    def forward(self, stoch, deter, action):
        """Deterministic state transition (block-GRU style)."""
        # (B, S), (B, D), (B, A)
        B = action.shape[0]

        stoch = stoch.reshape(B, -1)
        action = action / torch.clip(torch.abs(action), min=1.0).detach()
        x0 = self._dyn_in0(deter)
        x1 = self._dyn_in1(stoch)
        x2 = self._dyn_in2(action)

        x = torch.cat([x0, x1, x2], -1)
        x = x.unsqueeze(-2).expand(-1, self.blocks, -1)
        x = self.group2flat(torch.cat([self.flat2group(deter), x], -1))

        x = self._dyn_hid(x)
        x = self._dyn_gru(x)

        gates = torch.chunk(self.flat2group(x), 3, dim=-1)
        reset, cand, update = (self.group2flat(x) for x in gates)
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update - 1)
        return update * cand + (1 - update) * deter


class IWMPredictor(nn.Module):
    """Produces state-dependent A (n x n) and B (n x m) matrices for IWM dynamics.

    Given (h_t, z_{t-2}, a_{t-2}), outputs matrices used in:
        delta_z_t = A @ delta_z_{t-1} + B @ delta_a_{t-1}
    """

    def __init__(self, deter, stoch, act_dim, hidden, act="SiLU"):
        super().__init__()
        self._stoch = stoch
        self._act_dim = act_dim
        inp_dim = deter + stoch + act_dim
        out_dim = stoch * stoch + stoch * act_dim
        act_fn = getattr(torch.nn, act)
        self.net = nn.Sequential(
            nn.Linear(inp_dim, hidden, bias=True),
            nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32),
            act_fn(),
            nn.Linear(hidden, hidden, bias=True),
            nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32),
            act_fn(),
            nn.Linear(hidden, hidden, bias=True),
            nn.RMSNorm(hidden, eps=1e-04, dtype=torch.float32),
            act_fn(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, deter, prev_prev_stoch, prev_prev_action):
        """Compute A, B matrices from (h_t, z_{t-2}, a_{t-2})."""
        # deter: (B, D), prev_prev_stoch: (B, S), prev_prev_action: (B, A)
        inp = torch.cat([deter, prev_prev_stoch, prev_prev_action], dim=-1)
        ab_out = self.net(inp)
        n, m = self._stoch, self._act_dim
        A = ab_out[..., :n * n].reshape(*ab_out.shape[:-1], n, n)
        B = ab_out[..., n * n:].reshape(*ab_out.shape[:-1], n, m)
        return A, B


class RSSM(nn.Module):
    def __init__(self, config, embed_size, act_dim):
        super().__init__()
        self._stoch = int(config.stoch)
        self._deter = int(config.deter)
        self._hidden = int(config.hidden)
        act = getattr(torch.nn, config.act)
        self._device = torch.device(config.device)
        self._act_dim = act_dim
        self._obs_layers = int(config.obs_layers)
        self._dyn_layers = int(config.dyn_layers)
        self._blocks = int(config.blocks)
        self._min_std = float(config.min_std)
        self._max_std = float(config.max_std)
        self._z_clip = float(config.z_clip)
        self._iwm_delta_clip = float(config.iwm_delta_clip)

        self.flat_stoch = self._stoch
        self.feat_size = self.flat_stoch + self._deter

        # Augmented state used by the analytical-gradient (pathwise) optimizer:
        #     xi_t = [z_t, h_t, delta_z_t, a_{t-1}]
        # It makes the incremental dynamics Markovian and lets the actor and
        # critic condition on the latent increment and the previous action.
        self.aug_feat_size = 2 * self.flat_stoch + self._deter + act_dim

        self._deter_net = Deter(
            self._deter,
            self.flat_stoch,
            act_dim,
            self._hidden,
            blocks=self._blocks,
            dynlayers=self._dyn_layers,
            act=config.act,
        )

        # Encoder (posterior): outputs mean and raw_std (2 * stoch total)
        self._obs_net = nn.Sequential()
        inp_dim = self._deter + embed_size
        for i in range(self._obs_layers):
            self._obs_net.add_module(f"obs_net_{i}", nn.Linear(inp_dim, self._hidden, bias=True))
            self._obs_net.add_module(f"obs_net_n_{i}", nn.RMSNorm(self._hidden, eps=1e-04, dtype=torch.float32))
            self._obs_net.add_module(f"obs_net_a_{i}", act())
            inp_dim = self._hidden
        self._obs_net.add_module("obs_net_out", nn.Linear(inp_dim, 2 * self._stoch, bias=True))

        # IWM dynamics predictor
        self._iwm = IWMPredictor(
            self._deter,
            self._stoch,
            act_dim,
            int(config.iwm_hidden),
            act=config.act,
        )
        print("\n\nIWMPredictor\n\n")

        self.apply(weight_init_)

    def initial(self, batch_size):
        """Return an initial latent state."""
        # (B, D), (B, S)
        deter = torch.zeros(batch_size, self._deter, dtype=torch.float32, device=self._device)
        stoch = torch.zeros(batch_size, self._stoch, dtype=torch.float32, device=self._device)
        return stoch, deter

    def _sample_posterior(self, deter, embed):
        """Sample continuous stochastic state from the Gaussian posterior."""
        x = torch.cat([deter, embed], dim=-1)
        stats = self._obs_net(x)
        raw_mean, raw_std = stats.chunk(2, dim=-1)
        mean = torch.tanh(raw_mean)
        std = self._min_std + (self._max_std - self._min_std) * torch.sigmoid(raw_std)
        stoch = torch.clamp(mean + std * torch.randn_like(std), -self._z_clip, self._z_clip)
        return stoch, mean, std

    def observe(self, embed, action, initial, reset):
        """Posterior rollout with IWM predictions.

        Returns
        -------
        stochs : (B, T, S) posterior stochastic states
        deters : (B, T, D) deterministic states
        z_hats : (B, T, S) IWM-predicted stochastic states
        means  : (B, T, S) posterior means
        stds   : (B, T, S) posterior standard deviations
        """
        L = action.shape[1]
        B = action.shape[0]
        stoch, deter = initial

        # IWM history: z_{i-2} and the action used at GRU step i-1
        prev_prev_stoch = torch.zeros(B, self._stoch, device=self._device, dtype=stoch.dtype)
        prev_gru_action = torch.zeros(B, self._act_dim, device=self._device, dtype=stoch.dtype)

        stochs, deters, z_hats, means, stds = [], [], [], [], []
        for i in range(L):
            r = reset[:, i]

            # Reset state on episode boundaries
            stoch = torch.where(rpad(r, stoch.dim() - int(r.dim())), torch.zeros_like(stoch), stoch)
            deter = torch.where(rpad(r, deter.dim() - int(r.dim())), torch.zeros_like(deter), deter)
            cur_action = action[:, i]
            cur_action_m = torch.where(rpad(r, cur_action.dim() - int(r.dim())), torch.zeros_like(cur_action), cur_action)

            # Reset IWM history on episode boundaries
            prev_prev_stoch = torch.where(
                rpad(r, prev_prev_stoch.dim() - int(r.dim())), torch.zeros_like(prev_prev_stoch), prev_prev_stoch
            )
            prev_gru_action = torch.where(
                rpad(r, prev_gru_action.dim() - int(r.dim())), torch.zeros_like(prev_gru_action), prev_gru_action
            )

            # z_{i-1} before GRU overwrites stoch
            stoch_input = stoch

            # h_i = GRU(z_{i-1}, h_{i-1}, action[:, i])
            deter = self._deter_net(stoch, deter, cur_action_m)

            # z_i ~ q(z_i | h_i, embed_i)
            stoch, _mean, _std = self._sample_posterior(deter, embed[:, i])

            # IWM prediction: z_hat_i = z_{i-1} + A(...) @ dz + B(...) @ da
            A, B_mat = self._iwm(deter, prev_prev_stoch, prev_gru_action)
            delta_z = (stoch_input - prev_prev_stoch).unsqueeze(-1)
            delta_a = (cur_action_m - prev_gru_action).unsqueeze(-1)
            dz_pred = torch.bmm(A, delta_z).squeeze(-1) + torch.bmm(B_mat, delta_a).squeeze(-1)
            dz_pred = torch.clamp(dz_pred, -self._iwm_delta_clip, self._iwm_delta_clip)
            z_hat = torch.clamp(stoch_input + dz_pred, -self._z_clip, self._z_clip)

            stochs.append(stoch)
            deters.append(deter)
            z_hats.append(z_hat)
            means.append(_mean)
            stds.append(_std)

            # Shift history: z_{i-1} becomes z_{i-2} for next step
            prev_prev_stoch = stoch_input
            prev_gru_action = cur_action_m

        stochs = torch.stack(stochs, dim=1)
        deters = torch.stack(deters, dim=1)
        z_hats = torch.stack(z_hats, dim=1)
        means = torch.stack(means, dim=1)
        stds = torch.stack(stds, dim=1)
        return stochs, deters, z_hats, means, stds

    def obs_step(self, stoch, deter, prev_action, embed, reset):
        """Single posterior step (used during inference / act)."""
        # (B, S), (B, D), (B, A), (B, E), (B,)
        stoch = torch.where(rpad(reset, stoch.dim() - int(reset.dim())), torch.zeros_like(stoch), stoch)
        deter = torch.where(rpad(reset, deter.dim() - int(reset.dim())), torch.zeros_like(deter), deter)
        prev_action = torch.where(
            rpad(reset, prev_action.dim() - int(reset.dim())), torch.zeros_like(prev_action), prev_action
        )

        deter = self._deter_net(stoch, deter, prev_action)
        stoch, mean, std = self._sample_posterior(deter, embed)
        return stoch, deter, mean, std

    def img_step(self, stoch, deter, prev_action, prev_stoch, prev_prev_action):
        """Single imagination step using IWM dynamics (no observation)."""
        # stoch = z_{t-1}, prev_stoch = z_{t-2}
        # prev_action = a_{t-1} (GRU input), prev_prev_action = a_{t-2}
        deter = self._deter_net(stoch, deter, prev_action)
        A, B_mat = self._iwm(deter, prev_stoch, prev_prev_action)
        delta_z = (stoch - prev_stoch).unsqueeze(-1)
        delta_a = (prev_action - prev_prev_action).unsqueeze(-1)
        dz_pred = torch.bmm(A, delta_z).squeeze(-1) + torch.bmm(B_mat, delta_a).squeeze(-1)
        dz_pred = torch.clamp(dz_pred, -self._iwm_delta_clip, self._iwm_delta_clip)
        z_hat = torch.clamp(stoch + dz_pred, -self._z_clip, self._z_clip)
        return z_hat, deter

    def imagine_with_action(self, stoch, deter, actions, prev_stoch=None, prev_action=None):
        """Roll out IWM dynamics given a sequence of actions."""
        # (B, S), (B, D), (B, T, A)
        L = actions.shape[1]
        if prev_stoch is None:
            prev_stoch = torch.zeros_like(stoch)
        if prev_action is None:
            prev_action = torch.zeros(stoch.shape[0], self._act_dim, device=self._device, dtype=stoch.dtype)

        stochs, deters = [], []
        for i in range(L):
            new_stoch, deter = self.img_step(stoch, deter, actions[:, i], prev_stoch, prev_action)
            prev_stoch = stoch
            prev_action = actions[:, i]
            stoch = new_stoch
            stochs.append(stoch)
            deters.append(deter)

        stochs = torch.stack(stochs, dim=1)
        deters = torch.stack(deters, dim=1)
        return stochs, deters

    def get_feat(self, stoch, deter):
        """Concatenate stoch and deter into a feature vector."""
        # stoch: (B, S), deter: (B, D) -> (B, S + D)
        return torch.cat([stoch, deter], -1)

    def get_aug_feat(self, stoch, deter, delta_stoch, prev_action):
        """Concatenate the augmented state xi_t = [z_t, h_t, dz_t, a_{t-1}]."""
        # (B, S), (B, D), (B, S), (B, A) -> (B, 2*S + D + A)
        return torch.cat([stoch, deter, delta_stoch, prev_action], -1)

    def img_step_aug(self, stoch, deter, delta_stoch, prev_action, action):
        """One imagination step with the augmented incremental state.

        This is the abstract transition xi_{t+1} = F_phi(xi_t, a_t) with

            h_{t+1}  = GRU(z_t, h_t, a_t)
            z_{t-1}  = z_t - dz_t
            dz_{t+1} = A(h_{t+1}, z_{t-1}, a_{t-1}) dz_t
                     + B(h_{t+1}, z_{t-1}, a_{t-1}) (a_t - a_{t-1})
            z_{t+1}  = z_t + dz_{t+1}

        Equivalently, the analytical action Jacobian is

            dz_{t+1}/da_t = B
                + [dA/dh_{t+1} * dz_t + dB/dh_{t+1} * (a_t-a_{t-1})] G_a,
            dh_{t+1}/da_t = G_a,

        where G_a = dh_{t+1}/da_t.  Differentiating this method with respect
        to ``action`` (reverse-mode autograd) evaluates exactly that Jacobian;
        this is what makes the pathwise actor gradient "analytical".  Module
        parameters may have requires_grad=False (frozen): gradients still flow
        to the function inputs and therefore to the policy.
        """
        # (B, S), (B, D), (B, S), (B, A), (B, A)
        deter = self._deter_net(stoch, deter, action)
        stoch_prev = stoch - delta_stoch
        A, B_mat = self._iwm(deter, stoch_prev, prev_action)
        delta_action = action - prev_action
        dz_pred = (
            torch.bmm(A, delta_stoch.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(B_mat, delta_action.unsqueeze(-1)).squeeze(-1)
        )
        dz_pred = torch.clamp(dz_pred, -self._iwm_delta_clip, self._iwm_delta_clip)
        stoch_next = torch.clamp(stoch + dz_pred, -self._z_clip, self._z_clip)
        # Use the realized increment so that the augmented state stays
        # consistent when the clamps are active.
        return stoch_next, deter, stoch_next - stoch

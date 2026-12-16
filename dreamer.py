import copy
from collections import OrderedDict
from contextlib import nullcontext

import torch
from tensordict import TensorDict
from torch import nn
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR

import distributions as dists
import networks
import rssm
import tools
from optim import LaProp, clip_grad_agc_
from tools import rpad, to_f32


class Dreamer(nn.Module):
    def __init__(self, config, obs_space, act_space):
        super().__init__()
        self.device = torch.device(config.device)
        self.act_entropy = float(config.act_entropy)
        self.imag_horizon = int(config.imag_horizon)
        self.horizon = int(config.horizon)
        self.lamb = float(config.lamb)
        self._free_bits = float(config.free_bits)
        self.return_ema = networks.ReturnEMA(device=self.device)
        self.act_dim = act_space.n if hasattr(act_space, "n") else sum(act_space.shape)

        # World model components
        shapes = {k: tuple(v.shape) for k, v in obs_space.spaces.items()}
        self.encoder = networks.MultiEncoder(config.encoder, shapes)
        self.embed_size = self.encoder.out_dim
        self.rssm = rssm.RSSM(
            config.rssm,
            self.embed_size,
            self.act_dim,
        )

        # === Analytical-gradient (pathwise) policy optimization ===
        # actor_grad="pathwise": differentiate the predicted return through the
        # differentiable incremental RSSM to obtain analytical action gradients.
        # actor_grad="reinforce": keep the conventional score-function loss.
        self.actor_grad = str(getattr(config, "actor_grad", "pathwise")).lower()
        if self.actor_grad not in ("pathwise", "reinforce"):
            raise ValueError(f"Unknown actor_grad: {self.actor_grad}")
        self.use_aug_feat = bool(getattr(config, "use_aug_feat", True))
        self.pathwise_batch_size = int(getattr(config, "pathwise_batch_size", 0) or 0)
        _pw_horizon = getattr(config, "pathwise_horizon", None)
        self.pathwise_horizon = self.imag_horizon if _pw_horizon is None else int(_pw_horizon)
        if self.actor_grad == "pathwise" and self.pathwise_horizon <= 0:
            raise ValueError("pathwise_horizon must be positive for actor_grad='pathwise'")
        self.pathwise_fp32 = bool(getattr(config, "pathwise_fp32", True))
        self.dyn_multistep = int(getattr(config, "dyn_multistep", 0) or 0)
        # The actor and critic condition on the augmented latent state when
        # use_aug_feat=True, and on [z_t, h_t] otherwise.
        self.ctrl_feat_size = (
            self.rssm.aug_feat_size if self.use_aug_feat else self.rssm.feat_size
        )

        # Decoder (always required for reconstruction loss)
        self.decoder = networks.MultiDecoder(
            config.decoder,
            self.rssm._deter,
            self.rssm.flat_stoch,
            shapes,
        )

        self.reward = networks.MLPHead(config.reward, self.rssm.feat_size)
        self.cont = networks.MLPHead(config.cont, self.rssm.feat_size)

        config.actor.shape = (act_space.n,) if hasattr(act_space, "n") else tuple(map(int, act_space.shape))
        self.act_discrete = False
        if hasattr(act_space, "multi_discrete"):
            config.actor.dist = config.actor.dist.multi_disc
            self.act_discrete = True
        elif hasattr(act_space, "discrete"):
            config.actor.dist = config.actor.dist.disc
            self.act_discrete = True
        else:
            config.actor.dist = config.actor.dist.cont

        # Actor-critic components
        self.actor = networks.MLPHead(config.actor, self.ctrl_feat_size)
        self.value = networks.MLPHead(config.critic, self.ctrl_feat_size)
        self.slow_target_update = int(config.slow_target_update)
        self.slow_target_fraction = float(config.slow_target_fraction)
        self._slow_value = copy.deepcopy(self.value)
        for param in self._slow_value.parameters():
            param.requires_grad = False
        self._slow_value_updates = 0

        self._loss_scales = dict(config.loss_scales)
        self._log_grads = bool(config.log_grads)

        # Expand recon scale to per-key
        recon = self._loss_scales.pop("recon")
        self._loss_scales.update({k: recon for k in self.decoder.all_keys})

        modules = {
            "rssm": self.rssm,
            "actor": self.actor,
            "value": self.value,
            "reward": self.reward,
            "cont": self.cont,
            "encoder": self.encoder,
            "decoder": self.decoder,
        }

        for key, module in modules.items():
            if isinstance(module, nn.Parameter):
                print(f"{module.numel():>14,}: {key}")
            else:
                print(f"{sum(p.numel() for p in module.parameters()):>14,}: {key}")
        self._named_params = OrderedDict()
        for name, module in modules.items():
            if isinstance(module, nn.Parameter):
                self._named_params[name] = module
            else:
                for param_name, param in module.named_parameters():
                    self._named_params[f"{name}.{param_name}"] = param
        print(f"Optimizer has: {sum(p.numel() for p in self._named_params.values())} parameters.")

        def _agc(params):
            clip_grad_agc_(params, float(config.agc), float(config.pmin), foreach=True)

        self._agc = _agc
        self._optimizer = LaProp(
            self._named_params.values(),
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
        )
        self._scaler = GradScaler()

        def lr_lambda(step):
            if config.warmup:
                return min(1.0, (step + 1) / config.warmup)
            return 1.0

        self._scheduler = LambdaLR(self._optimizer, lr_lambda=lr_lambda)

        self.train()
        self.clone_and_freeze()
        if config.compile:
            print("Compiling update function with torch.compile...")
            self._cal_grad = torch.compile(self._cal_grad, mode="reduce-overhead")

    def _update_slow_target(self):
        """Update slow-moving value target network."""
        if self._slow_value_updates % self.slow_target_update == 0:
            with torch.no_grad():
                mix = self.slow_target_fraction
                for v, s in zip(self.value.parameters(), self._slow_value.parameters()):
                    s.data.copy_(mix * v.data + (1 - mix) * s.data)
        self._slow_value_updates += 1

    def train(self, mode=True):
        super().train(mode)
        self._slow_value.train(False)
        return self

    def clone_and_freeze(self):
        self._frozen_encoder = copy.deepcopy(self.encoder)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.encoder.named_parameters(), self._frozen_encoder.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_rssm = copy.deepcopy(self.rssm)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.rssm.named_parameters(), self._frozen_rssm.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_reward = copy.deepcopy(self.reward)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.reward.named_parameters(), self._frozen_reward.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_cont = copy.deepcopy(self.cont)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.cont.named_parameters(), self._frozen_cont.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_actor = copy.deepcopy(self.actor)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.actor.named_parameters(), self._frozen_actor.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_value = copy.deepcopy(self.value)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.value.named_parameters(), self._frozen_value.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_slow_value = copy.deepcopy(self._slow_value)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self._slow_value.named_parameters(), self._frozen_slow_value.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.clone_and_freeze()
        return self

    def _ctrl_feat(self, rssm_module, stoch, deter, delta_stoch, prev_action):
        """Actor/critic input: augmented latent state or [z, h]."""
        if self.use_aug_feat:
            return rssm_module.get_aug_feat(stoch, deter, delta_stoch, prev_action)
        return rssm_module.get_feat(stoch, deter)

    @torch.no_grad()
    def act(self, obs, state, eval=False):
        """Policy inference step."""
        # obs: dict of (B, *), state: (stoch: (B, S), deter: (B, D), prev_action: (B, A))
        torch.compiler.cudagraph_mark_step_begin()
        p_obs = self.preprocess(obs)
        embed = self._frozen_encoder(p_obs)
        prev_stoch, prev_deter, prev_action = (
            state["stoch"],
            state["deter"],
            state["prev_action"],
        )
        # obs_step returns (stoch, deter, mean, std); discard mean and std
        stoch, deter, _, _ = self._frozen_rssm.obs_step(prev_stoch, prev_deter, prev_action, embed, obs["is_first"])
        # Augmented state uses dz_t = z_t - z_{t-1}, with z_{t-1}=0 and
        # a_{t-1}=0 at episode boundaries (obs_step resets the dynamics there).
        reset = rpad(obs["is_first"], stoch.dim() - obs["is_first"].dim()).bool()
        prev_stoch = torch.where(reset, torch.zeros_like(prev_stoch), prev_stoch)
        prev_action = torch.where(reset, torch.zeros_like(prev_action), prev_action)
        delta_stoch = stoch - prev_stoch
        feat = self._ctrl_feat(
            self._frozen_rssm, stoch, deter, delta_stoch, prev_action
        )
        action_dist = self._frozen_actor(feat)
        action = action_dist.mode if eval else action_dist.rsample()
        return action, TensorDict(
            {"stoch": stoch, "deter": deter, "prev_action": action},
            batch_size=state.batch_size,
        )

    @torch.no_grad()
    def get_initial_state(self, B):
        stoch, deter = self.rssm.initial(B)
        action = torch.zeros(B, self.act_dim, dtype=torch.float32, device=self.device)
        return TensorDict({"stoch": stoch, "deter": deter, "prev_action": action}, batch_size=(B,))

    @torch.no_grad()
    def video_pred(self, data, initial):
        torch.compiler.cudagraph_mark_step_begin()
        p_data = self.preprocess(data)
        return self._video_pred(p_data, initial)

    def _video_pred(self, data, initial):
        """Video prediction utility."""
        B = min(data["action"].shape[0], 6)
        embed = self.encoder(data)

        post_stoch, post_deter, _, _, _ = self.rssm.observe(
            embed[:B, :5],
            data["action"][:B, :5],
            tuple(val[:B] for val in initial),
            data["is_first"][:B, :5],
        )
        recon = self.decoder(post_stoch, post_deter)["image"].mode()[:B]
        init_stoch, init_deter = post_stoch[:, -1], post_deter[:, -1]
        # Pass history for IWM: second-to-last stoch and its corresponding action
        prev_stoch = post_stoch[:, -2] if post_stoch.shape[1] >= 2 else torch.zeros_like(init_stoch)
        prev_action = data["action"][:B, 3] if data["action"].shape[1] >= 4 else torch.zeros(B, self.act_dim, device=self.device)
        prior_stoch, prior_deter = self.rssm.imagine_with_action(
            init_stoch,
            init_deter,
            data["action"][:B, 5:],
            prev_stoch=prev_stoch,
            prev_action=prev_action,
        )
        openl = self.decoder(prior_stoch, prior_deter)["image"].mode()
        model = torch.cat([recon[:, :5], openl], 1)
        truth = data["image"][:B]
        error = (model - truth + 1.0) / 2.0
        return torch.cat([truth, model, error], 2)

    def update(self, replay_buffer):
        """Sample a batch from replay and perform one optimization step."""
        data, index, initial = replay_buffer.sample()
        torch.compiler.cudagraph_mark_step_begin()
        p_data = self.preprocess(data)
        self._update_slow_target()
        metrics = {}
        with autocast(device_type=self.device.type, dtype=torch.float16):
            (stoch, deter), mets = self._cal_grad(p_data, initial)
        self._scaler.unscale_(self._optimizer)
        if self._log_grads:
            old_params = [p.data.clone().detach() for p in self._named_params.values()]
            grads = [p.grad for p in self._named_params.values() if p.grad is not None]
            grad_norm = tools.compute_global_norm(grads)
            grad_rms = tools.compute_rms(grads)
            mets["opt/grad_norm"] = grad_norm
            mets["opt/grad_rms"] = grad_rms
        self._agc(self._named_params.values())
        self._scaler.step(self._optimizer)
        self._scaler.update()
        self._scheduler.step()
        self._optimizer.zero_grad(set_to_none=True)
        mets["opt/lr"] = self._scheduler.get_lr()[0]
        mets["opt/grad_scale"] = self._scaler.get_scale()
        if self._log_grads:
            updates = [(new - old) for (new, old) in zip(self._named_params.values(), old_params)]
            update_rms = tools.compute_rms(updates)
            params_rms = tools.compute_rms(self._named_params.values())
            mets["opt/param_rms"] = params_rms
            mets["opt/update_rms"] = update_rms
        metrics.update(mets)
        replay_buffer.update(index, stoch.detach(), deter.detach())
        return metrics

    def _cal_grad(self, data, initial):
        """Compute gradients for one batch.

        World-model training keeps the original objective (reconstruction,
        reward, continuation, one-step IWM loss).  The actor is optimized with
        pathwise (analytical) gradients through imagined latent trajectories of
        the incremental RSSM:

            xi_t = [z_t, h_t, dz_t, a_{t-1}]
            xi_{t+1} = F_phi(xi_t, a_t)
            J_H = sum_{t=0}^{H-1} gamma^t C_t r_{t+1}
                  + gamma^H C_H V(xi_H),      C_t = prod_{j<=t} c_j.

        The gradient with respect to each action is the analytical Jacobian of
        the incremental transition (see ``rssm.RSSM.img_step_aug``).  Reverse-
        mode autograd through ``img_step_aug`` evaluates it exactly, so the
        actor loss does not rely on a score-function estimator.

        The ``_frozen_*`` modules share parameter storage with the online
        modules but expose ``requires_grad=False`` parameters.  This freezes
        the world model and critic during the actor update while still
        propagating gradients through their inputs (the actions).
        """
        # data: dict of (B, T, *), initial: (stoch: (B, S), deter: (B, D))
        losses = {}
        metrics = {}
        B, T = data.shape

        # === World model: posterior rollout with IWM predictions ===
        embed = self.encoder(data)
        # (B, T, S), (B, T, D), (B, T, S), (B, T, S), (B, T, S)
        post_stoch, post_deter, z_hats, post_means, post_stds = self.rssm.observe(
            embed, data["action"], initial, data["is_first"]
        )

        # IWM dynamics loss (MSE), skip first 2 timesteps (insufficient history).
        # Detach the posterior target so this loss only trains the IWM predictor,
        # not the encoder/posterior (which would incentivize std collapse).
        losses["dyn"] = torch.mean((post_stoch[:, 2:].detach() - z_hats[:, 2:]) ** 2)

        # KL regularization: KL(N(mean, std) || N(0, 1)) with free bits.
        # Prevents the posterior std from collapsing to zero.
        kl_per_dim = -0.5 * (1.0 + 2.0 * torch.log(post_stds) - post_means ** 2 - post_stds ** 2)
        kl_total = kl_per_dim.sum(dim=-1)
        losses["kl"] = torch.mean(torch.clamp(kl_total, min=self._free_bits))

        # === Reconstruction loss (decoder) ===
        recon_losses = {
            key: torch.mean(-dist.log_prob(data[key])) for key, dist in self.decoder(post_stoch, post_deter).items()
        }
        losses.update(recon_losses)

        # === Reward and continue ===
        feat = self.rssm.get_feat(post_stoch, post_deter)
        r_hat = self.reward(feat).mode()
        losses["rew"] = torch.mean((r_hat - dists.symlog(to_f32(data["reward"]))) ** 2)
        cont = 1.0 - to_f32(data["is_terminal"])
        losses["con"] = torch.mean(-self.cont(feat).log_prob(cont))

        # Metrics
        metrics["z_mean"] = torch.mean(post_stoch)
        metrics["z_std"] = torch.std(post_stoch)
        metrics["posterior_std"] = torch.mean(post_stds)
        metrics["kl"] = losses["kl"].detach()
        metrics["z_hat_mse"] = losses["dyn"].detach()

        # Episode-boundary mask matching RSSM.observe(): at is_first the
        # previous latent and action are reset to zero.
        reset_seq = data["is_first"].bool()  # (B, T, 1)

        # === Optional multi-step autoregressive IWM loss ===
        # Teacher-forced K-step rollout from posterior states.  The context
        # inputs are detached so only the dynamics model (GRU + A/B) is trained.
        # Steps crossing an episode reset are masked out.
        if self.dyn_multistep > 0 and T > 2:
            K = min(self.dyn_multistep, T - 2)
            init_stoch = initial[0].detach()
            ms_stoch = post_stoch[:, 0].detach()
            ms_deter = post_deter[:, 0].detach()
            ms_delta = (post_stoch[:, 0] - init_stoch).detach()
            ms_prev_action = data["action"][:, 0].detach()
            # Boundary at the first data step: z_{t-1}=0, a_{t-1}=0.
            start_reset = reset_seq[:, 0]
            ms_delta = torch.where(start_reset, post_stoch[:, 0].detach(), ms_delta)
            ms_prev_action = torch.where(
                start_reset, torch.zeros_like(ms_prev_action), ms_prev_action
            )
            ms_preds = []
            for k in range(K):
                ms_action = data["action"][:, k + 1].detach()
                ms_stoch, ms_deter, ms_delta = self.rssm.img_step_aug(
                    ms_stoch, ms_deter, ms_delta, ms_prev_action, ms_action
                )
                ms_preds.append(ms_stoch)
                ms_prev_action = ms_action
            ms_preds = torch.stack(ms_preds, dim=1)
            ms_targets = post_stoch[:, 1 : K + 1].detach()
            # Valid if no episode reset occurs among the predicted steps.
            ms_valid = torch.cumsum(reset_seq[:, 1 : K + 1], dim=1) == 0
            ms_sq = ((ms_targets - ms_preds) ** 2).mean(dim=-1, keepdim=True)
            losses["dyn_multi"] = (ms_sq * ms_valid).sum() / ms_valid.sum().clamp_min(1)
            metrics["z_hat_mse_multi"] = losses["dyn_multi"].detach()

        # === Replay sequences for the augmented latent state ===
        init_stoch, _ = initial
        # z_{t-1} for every posterior state in the window
        prev_stoch_seq = torch.cat(
            [init_stoch[:, None], post_stoch[:, :-1]], dim=1
        )
        # dz_t = z_t - z_{t-1}; a_{t-1} is the action that produced z_t.
        delta_stoch_seq = post_stoch - prev_stoch_seq
        prev_action_seq = data["action"]
        # Apply the same episode reset as RSSM.observe().
        delta_stoch_seq = torch.where(reset_seq, post_stoch, delta_stoch_seq)
        prev_action_seq = torch.where(
            reset_seq, torch.zeros_like(prev_action_seq), prev_action_seq
        )
        ctrl_feat = self._ctrl_feat(
            self.rssm, post_stoch, post_deter, delta_stoch_seq, prev_action_seq
        )

        # === Imagination rollout for actor-critic (no-grad targets/metrics) ===
        # Expanded start states for IWM imagination.
        flat_stoch = post_stoch.reshape(-1, post_stoch.shape[-1]).detach()
        flat_deter = post_deter.reshape(-1, post_deter.shape[-1]).detach()
        flat_delta_stoch = delta_stoch_seq.reshape(-1, delta_stoch_seq.shape[-1]).detach()
        flat_prev_action = prev_action_seq.reshape(-1, self.act_dim).detach()
        start = (flat_stoch, flat_deter, flat_delta_stoch, flat_prev_action)

        imag_feat, imag_ctrl_feat, imag_action = self._imagine(start, self.imag_horizon + 1)
        imag_feat, imag_ctrl_feat, imag_action = (
            imag_feat.detach(),
            imag_ctrl_feat.detach(),
            imag_action.detach(),
        )

        # The reward head predicts symlog(reward); convert back to real space
        # so returns and value targets are on a consistent scale.
        imag_reward = dists.symexp(self._frozen_reward(imag_feat).mode())
        imag_cont = self._frozen_cont(imag_feat).mean
        imag_value = self._frozen_value(imag_ctrl_feat).mode()
        imag_slow_value = self._frozen_slow_value(imag_ctrl_feat).mode()
        disc = 1 - 1 / self.horizon
        weight = torch.cumprod(imag_cont * disc, dim=1)
        last = torch.zeros_like(imag_cont)
        term = 1 - imag_cont
        ret = self._lambda_return(
            last, term, imag_reward, imag_value, imag_value, disc, self.lamb
        )
        ret_offset, ret_scale = self.return_ema(ret)
        adv = (ret - imag_value[:, :-1]) / ret_scale

        if self.actor_grad == "pathwise":
            # Analytical pathwise actor gradient through the differentiable
            # incremental RSSM (world model and critic parameters frozen).
            losses["policy"], pathwise_metrics = self._pathwise_actor_loss(
                start, ret_scale
            )
            metrics.update(pathwise_metrics)
            metrics["action_entropy"] = pathwise_metrics["pathwise_entropy"]
        else:
            # Conventional score-function (REINFORCE) actor update.
            policy = self.actor(imag_ctrl_feat)
            logpi = policy.log_prob(imag_action)[:, :-1].unsqueeze(-1)
            entropy = policy.entropy()[:, :-1].unsqueeze(-1)
            losses["policy"] = torch.mean(
                weight[:, :-1].detach() * -(logpi * adv.detach() + self.act_entropy * entropy)
            )
            metrics["action_entropy"] = torch.mean(entropy)

        imag_value_dist = self.value(imag_ctrl_feat)
        tar_padded = torch.cat([ret, 0 * ret[:, -1:]], 1)
        losses["value"] = torch.mean(
            weight[:, :-1].detach()
            * (-imag_value_dist.log_prob(tar_padded.detach()) - imag_value_dist.log_prob(imag_slow_value.detach()))[
                :, :-1
            ].unsqueeze(-1)
        )

        ret_normed = (ret - ret_offset) / ret_scale
        metrics["ret"] = torch.mean(ret_normed)
        metrics["ret_005"] = self.return_ema.ema_vals[0]
        metrics["ret_095"] = self.return_ema.ema_vals[1]
        metrics["adv"] = torch.mean(adv)
        metrics["adv_std"] = torch.std(adv)
        metrics["con"] = torch.mean(imag_cont)
        metrics["rew"] = torch.mean(imag_reward)
        metrics["val"] = torch.mean(imag_value)
        metrics["tar"] = torch.mean(ret)
        metrics["slowval"] = torch.mean(imag_slow_value)
        metrics["weight"] = torch.mean(weight)
        metrics.update(tools.tensorstats(imag_action, "action"))

        # === Replay-based value learning ===
        last, term, reward = (
            to_f32(data["is_last"]),
            to_f32(data["is_terminal"]),
            to_f32(data["reward"]),
        )

        # Bootstrapping values as targets (detached from the world-model graph).
        with torch.no_grad():
            boot = ret[:, 0].reshape(B, T, 1)
            value = self._frozen_value(ctrl_feat).mode()
            slow_value = self._frozen_slow_value(ctrl_feat).mode()
        disc = 1 - 1 / self.horizon
        weight = 1.0 - last
        ret = self._lambda_return(last, term, reward, value, boot, disc, self.lamb)

        ret_padded = torch.cat([ret, 0 * ret[:, -1:]], 1)

        value_dist = self.value(ctrl_feat)
        losses["repval"] = torch.mean(
            weight[:, :-1]
            * (-value_dist.log_prob(ret_padded.detach()) - value_dist.log_prob(slow_value.detach()))[:, :-1].unsqueeze(
                -1
            )
        )

        metrics.update(tools.tensorstats(ret, "ret_replay"))
        metrics.update(tools.tensorstats(value, "value_replay"))
        metrics.update(tools.tensorstats(slow_value, "slow_value_replay"))

        total_loss = sum([v * self._loss_scales[k] for k, v in losses.items()])
        self._scaler.scale(total_loss).backward()

        metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
        metrics.update({"opt/loss": total_loss})
        return (post_stoch, post_deter), metrics

    @torch.no_grad()
    def _imagine(self, start, imag_horizon):
        """Roll out the policy in latent space using IWM dynamics.

        Returns both the standard features (for the reward/continuation heads)
        and the actor/critic features (augmented latent state when enabled).
        """
        stoch, deter, delta_stoch, prev_action = start
        feats = []
        ctrl_feats = []
        actions = []
        for _ in range(imag_horizon):
            feats.append(self._frozen_rssm.get_feat(stoch, deter))
            ctrl_feat = self._ctrl_feat(
                self._frozen_rssm, stoch, deter, delta_stoch, prev_action
            )
            ctrl_feats.append(ctrl_feat)
            action = self._frozen_actor(ctrl_feat).rsample()
            actions.append(action)
            stoch, deter, delta_stoch = self._frozen_rssm.img_step_aug(
                stoch, deter, delta_stoch, prev_action, action
            )
            prev_action = action

        return (
            torch.stack(feats, dim=1),
            torch.stack(ctrl_feats, dim=1),
            torch.stack(actions, dim=1),
        )

    @staticmethod
    def _pathwise_return(rewards, conts, terminal_value, discount):
        """Continuation-weighted short-horizon return (Eq. 16).

        ``rewards[:, t] = r_{t+1}`` and ``conts[:, t] = c_{t+1}``:

            J_H = sum_{t=0}^{H-1} gamma^t C_t r_{t+1}
                  + gamma^H C_H V(xi_H),   C_0=1, C_{t+1}=C_t c_{t+1}.
        """
        cum_conts = torch.cumprod(conts, dim=1)
        # C_t (not C_{t+1}) weights r_{t+1}: [C_0, C_1, ..., C_{H-1}].
        reward_weights = torch.cat(
            [torch.ones_like(cum_conts[:, :1]), cum_conts[:, :-1]], dim=1
        )
        horizon = rewards.shape[1]
        discounts = discount ** torch.arange(
            horizon, dtype=rewards.dtype, device=rewards.device
        ).view(1, -1, 1)
        returns = (discounts * reward_weights * rewards).sum(dim=1)
        # Terminal weight is C_H = prod_{j=1..H} c_j = cum_conts[:, -1].
        return returns + (discount ** horizon) * cum_conts[:, -1] * terminal_value

    def _pathwise_actor_loss(self, start, ret_scale):
        """Analytical pathwise actor objective through imagined trajectories.

        Implements the continuation-weighted short-horizon objective

            J_H = sum_{t=0}^{H-1} gamma^t C_t r_{t+1}
                  + gamma^H C_H V(xi_H),      C_t = prod_{j<=t} c_j,

        using the differentiable incremental transition
        ``xi_{t+1} = F_phi(xi_t, a_t)``.  Gradients w.r.t. the actions are the
        analytical Jacobians of the increment dynamics; autograd through
        ``img_step_aug`` evaluates them exactly (including the GRU path and the
        context dependence of A and B).  The world-model, reward, continuation
        and critic parameters are frozen during this loss (the ``_frozen_*``
        modules expose requires_grad=False parameters), but their inputs remain
        differentiable, as recommended by MAAC/SuperMimic-style pathwise
        optimization.
        """
        stoch, deter, delta_stoch, prev_action = start
        if self.pathwise_fp32:
            # The outer training step runs under fp16 autocast; with autocast
            # disabled below, the rollout inputs must be fp32 to match the
            # fp32 module parameters.
            stoch = stoch.float()
            deter = deter.float()
            delta_stoch = delta_stoch.float()
            prev_action = prev_action.float()
        n = stoch.shape[0]
        if 0 < self.pathwise_batch_size < n:
            # Limit BPTT cost/memory: sample a subset of starting states.
            idx = torch.randperm(n, device=stoch.device)[: self.pathwise_batch_size]
            stoch = stoch[idx]
            deter = deter[idx]
            delta_stoch = delta_stoch[idx]
            prev_action = prev_action[idx]

        horizon = self.pathwise_horizon
        discount = 1.0 - 1.0 / self.horizon
        # BPTT through the long horizon is more stable in fp32.
        ctx = (
            torch.autocast(device_type=self.device.type, enabled=False)
            if self.pathwise_fp32
            else nullcontext()
        )

        with ctx:
            step_rewards = []
            step_conts = []
            step_entropies = []
            for _ in range(horizon):
                ctrl_feat = self._ctrl_feat(
                    self._frozen_rssm, stoch, deter, delta_stoch, prev_action
                )
                policy = self.actor(ctrl_feat)
                action = policy.rsample()
                step_entropies.append(policy.entropy().unsqueeze(-1))

                next_stoch, next_deter, next_delta_stoch = self._frozen_rssm.img_step_aug(
                    stoch, deter, delta_stoch, prev_action, action
                )
                next_feat = self._frozen_rssm.get_feat(next_stoch, next_deter)
                step_rewards.append(dists.symexp(self._frozen_reward(next_feat).mode()))
                step_conts.append(self._frozen_cont(next_feat).mean)

                stoch, deter, delta_stoch = next_stoch, next_deter, next_delta_stoch
                prev_action = action

            terminal_feat = self._ctrl_feat(
                self._frozen_rssm, stoch, deter, delta_stoch, prev_action
            )
            terminal_value = self._frozen_value(terminal_feat).mode()

            rewards = torch.stack(step_rewards, dim=1)  # (N, H, 1)
            conts = torch.stack(step_conts, dim=1)  # (N, H, 1)
            returns = self._pathwise_return(rewards, conts, terminal_value, discount)

            entropy = torch.stack(step_entropies, dim=1).mean()
            loss = -torch.mean(returns) / ret_scale.detach() - self.act_entropy * entropy

        metrics = {
            "pathwise_ret": torch.mean(returns).detach(),
            "pathwise_ret_std": returns.detach().std(unbiased=False),
            "pathwise_cont": torch.mean(conts).detach(),
            "pathwise_entropy": entropy.detach(),
        }
        return loss, metrics

    @torch.no_grad()
    def _lambda_return(self, last, term, reward, value, boot, disc, lamb):
        """
        lamb=1 means discounted Monte Carlo return.
        lamb=0 means fixed 1-step return.
        """
        assert last.shape == term.shape == reward.shape == value.shape == boot.shape
        live = (1 - to_f32(term))[:, 1:] * disc
        cont = (1 - to_f32(last))[:, 1:] * lamb
        interm = reward[:, 1:] + (1 - cont) * live * boot[:, 1:]
        out = [boot[:, -1]]
        for i in reversed(range(live.shape[1])):
            out.append(interm[:, i] + live[:, i] * cont[:, i] * out[-1])
        return torch.stack(list(reversed(out))[:-1], 1)

    @torch.no_grad()
    def preprocess(self, data):
        if "image" in data:
            data["image"] = to_f32(data["image"]) / 255.0
        return data

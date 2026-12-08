"""Sheet-aware nnU-Net trainers for the matched-compute ablation.

Arms (all ResEnc-L, identical plans, epochs and LR schedule):
  A  nnUNetTrainerSheetBase     plain CE+Dice, random init
  B  nnUNetTrainerSheetSSL      plain CE+Dice, encoder from an nnssl/OpenMind checkpoint
  C  nnUNetTrainerSheetGeo      B + sheet Skeleton Recall + distance + normal auxiliary heads
     nnUNetTrainerSheetGeoFast  C with the auxiliary targets computed on the GPU inside the loss
                                (stock data loading, so it trains at B's speed)

Environment knobs (read at trainer construction):
  SHEET_EPOCHS        total epochs (default 1000)
  SHEET_ITERS         iterations per epoch (default 250)
  SHEET_PRETRAINED    path to an nnssl checkpoint (arms B/C)
  SHEET_LAMBDAS       "skel,dist,normal" loss weights for arm C (default "1.0,0.5,0.2")
  SHEET_SKEL_WARMUP   epochs over which the skeleton weight ramps from 0 to its value (default 0)
  SHEET_SAVE_EVERY    write checkpoint_latest every N epochs (nnU-Net default 50)
  SHEET_LR            initial learning rate (nnU-Net default 1e-2)
  SHEET_WARMUP        linear learning-rate warm-up epochs before the poly decay (default 0); protects
                      a pretrained encoder from the random decoder's first large gradients
  SHEET_INIT_CKPT     nnU-Net checkpoint to initialise *all* network weights from (strict), e.g. a
                      128^3 run continued at a larger patch; nnU-Net's own loader skips seg layers
  SHEET_TARGET_WORKERS  not used directly; nnUNet_n_proc_DA controls worker count
  SHEET_EMA           per-iteration decay of an exponential moving average of all weights (default 0 = off),
                      e.g. 0.99995 (horizon 20,000 iterations = 80 epochs; before that horizon is reached it is the
                      exact mean of all updates so far). It never touches the optimisation: every
                      checkpoint X.pth gets a sibling X_ema.pth whose network_weights are the average (the stock
                      predictor loads it like any checkpoint), and resuming from X.pth restores the average from it.
  SHEET_ROLLBACK      rollbacks allowed when training diverges (default 3; 0 = off). At the end of every training
                      epoch, before nnU-Net saves anything, the weights are checked for NaN/inf; if any is found,
                      weights, optimizer, gradient scaler and EMA are restored from checkpoint_latest.pth (which the
                      same check guarantees to be finite) and the learning rate is halved for the rest of the run.
                      A non-finite loss alone does not count: mixed-precision gradient scaling skips such steps.

The auxiliary heads only exist during training. In eval mode the wrapper returns the
two segmentation channels, so the stock nnU-Net predictor works unchanged.
"""
from __future__ import annotations

import os
from os.path import isfile

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

from nnunet_comparison.sheet_targets import pack
from nnunet_comparison import sheet_targets_torch

N_SEG = 2
N_AUX = 4  # distance (1) + normal (3)


def _env_float_list(name, default):
    raw = os.environ.get(name)
    return [float(v) for v in raw.split(",")] if raw else list(default)


class WarmupPolyLRScheduler(PolyLRScheduler):
    """Linear warm-up to initial_lr over `warmup` epochs, then nnU-Net's poly decay to zero."""

    def __init__(self, optimizer, initial_lr: float, max_steps: int, warmup: int, exponent: float = 0.9):
        self.warmup = int(warmup)
        super().__init__(optimizer, initial_lr, max_steps, exponent)

    def lr_at(self, step: int) -> float:
        if step < self.warmup:
            return self.initial_lr * (step + 1) / self.warmup
        frac = (step - self.warmup) / max(1, self.max_steps - self.warmup)
        return self.initial_lr * max(0.0, 1 - frac) ** self.exponent

    def step(self, current_step=None):
        if current_step is None or current_step == -1:
            current_step = self.ctr
            self.ctr += 1
        for group in self.optimizer.param_groups:
            group["lr"] = self.lr_at(current_step)
        self._last_lr = [group["lr"] for group in self.optimizer.param_groups]


class _SheetTargetTransform:
    """Replaces the 1-channel label with [seg, skeleton, distance, d_valid, n_valid, n0, n1, n2]."""

    def __call__(self, **data_dict):
        seg = data_dict["segmentation"]
        arr = seg[0].numpy() if torch.is_tensor(seg) else seg[0]
        data_dict["segmentation"] = torch.from_numpy(pack(arr))
        return data_dict


class _AuxWrapper(nn.Module):
    """Adds auxiliary output channels; hides them in eval mode."""

    def __init__(self, net: nn.Module, n_seg: int):
        super().__init__()
        self.net = net
        self.n_seg = n_seg

    @property
    def decoder(self):
        return self.net.decoder

    @property
    def encoder(self):
        return self.net.encoder

    def forward(self, x):
        out = self.net(x)
        if self.training:
            return out
        if isinstance(out, (list, tuple)):
            return [o[:, : self.n_seg] for o in out]
        return out[:, : self.n_seg]


class nnUNetTrainerSheetBase(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("SHEET_EPOCHS", 1000))
        self.num_iterations_per_epoch = int(os.environ.get("SHEET_ITERS", 250))
        self.num_val_iterations_per_epoch = int(os.environ.get("SHEET_VAL_ITERS", 50))
        self.save_every = int(os.environ.get("SHEET_SAVE_EVERY", self.save_every))
        if os.environ.get("SHEET_LR"):
            self.initial_lr = float(os.environ["SHEET_LR"])
        self.ema_decay = float(os.environ.get("SHEET_EMA", 0) or 0)
        self._ema = None          # name -> fp32 average of every floating-point tensor of the state dict
        self._ema_src = None      # name -> live tensor (parameters and buffers of the unwrapped network)
        self._ema_alias = None    # every floating-point state-dict name -> the name under which its tensor is averaged
        self._ema_updates = 0
        self.rollback_max = int(os.environ.get("SHEET_ROLLBACK", 3))
        self._rollbacks = 0

    # --- exponential moving average of the weights ----------------------------
    def _plain_network(self):
        net = self.network.module if hasattr(self.network, "module") else self.network
        return net._orig_mod if hasattr(net, "_orig_mod") else net

    def _ema_init(self, state=None):
        live = self._plain_network().state_dict(keep_vars=True)
        # One tensor can sit under several names (nnU-Net registers every convolution block's modules twice, and the
        # decoder keeps a reference to the encoder: up to four names per encoder tensor). Each tensor is averaged once,
        # under its first name, and saved once; a state dict of either layout restores it.
        first = {}
        self._ema_alias = {k: first.setdefault(id(v), k) for k, v in live.items() if v.dtype.is_floating_point}
        self._ema_src = {k: live[k] for k in dict.fromkeys(self._ema_alias.values())}
        src = state if state is not None else {k: v.detach() for k, v in self._ema_src.items()}
        self._ema = {k: src[k].detach().to(self.device, torch.float32).clone() for k in self._ema_src}

    @torch.no_grad()
    def _ema_update(self):
        if self._ema is None:
            self._ema_init()
        self._ema_updates += 1
        # exact running mean of all updates until its horizon reaches 1/(1-decay), a plain EMA from then on
        d = min(self.ema_decay, self._ema_updates / (self._ema_updates + 1))
        keys = list(self._ema)
        avg = [self._ema[k] for k in keys]
        cur = [self._ema_src[k].detach().float() for k in keys]
        torch._foreach_mul_(avg, d)
        torch._foreach_add_(avg, cur, alpha=1 - d)

    def train_step(self, batch: dict) -> dict:
        out = super().train_step(batch)
        if self.ema_decay > 0:
            self._ema_update()
        return out

    def save_checkpoint(self, filename: str) -> None:
        super().save_checkpoint(filename)
        if self.ema_decay <= 0 or self._ema is None or self.local_rank != 0 or self.disable_checkpointing:
            return
        live = self._plain_network().state_dict()
        avg = {k: self._ema[k].to(live[k].dtype).cpu() for k in self._ema}
        weights = {k: (avg[self._ema_alias[k]] if k in self._ema_alias else v.detach().cpu()) for k, v in live.items()}
        out = filename[:-4] + "_ema.pth" if filename.endswith(".pth") else filename + "_ema"
        torch.save({"network_weights": weights, "current_epoch": self.current_epoch + 1,
                    "init_args": self.my_init_kwargs, "trainer_name": self.__class__.__name__,
                    "inference_allowed_mirroring_axes": self.inference_allowed_mirroring_axes,
                    "ema_decay": self.ema_decay, "ema_updates": self._ema_updates}, out + ".part")
        os.replace(out + ".part", out)  # a stop during the write leaves the previous file intact

    def load_checkpoint(self, filename_or_checkpoint) -> None:
        super().load_checkpoint(filename_or_checkpoint)
        if self.ema_decay <= 0 or not isinstance(filename_or_checkpoint, str):
            return
        path = filename_or_checkpoint[:-4] + "_ema.pth"
        if isfile(path):
            try:
                ck = torch.load(path, map_location="cpu", weights_only=False)
                self._ema_init(ck["network_weights"])
                self._ema_updates = int(ck.get("ema_updates", 0))
                self.print_to_log_file(f"EMA (decay {self.ema_decay}) restored from {path} after {self._ema_updates} updates")
            except Exception as e:  # an unreadable average must not stop the training: start it again
                self._ema, self._ema_updates = None, 0
                self.print_to_log_file(f"WARNING: EMA could not be restored from {path} ({type(e).__name__}: {e}); "
                                       f"it starts again from the loaded weights")
        else:
            self.print_to_log_file(f"EMA (decay {self.ema_decay}) starts from the loaded weights (no {path})")

    # --- automatic rollback when the weights stop being finite --------------------
    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        if self.rollback_max <= 0:
            return
        with torch.no_grad():
            finite = bool(torch.stack([torch.isfinite(p).all() for p in self._plain_network().parameters()]).all())
        if not finite:
            self._rollback()

    def _rollback(self):
        path = os.path.join(self.output_folder, "checkpoint_latest.pth")
        if self._rollbacks >= self.rollback_max or not isfile(path):
            raise RuntimeError(f"weights not finite at the end of epoch {self.current_epoch}; "
                               f"{'no checkpoint to restore' if not isfile(path) else 'no rollback left'}")
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self._plain_network().load_state_dict(ck["network_weights"])
        self.optimizer.load_state_dict(ck["optimizer_state"])
        if self.grad_scaler is not None and ck.get("grad_scaler_state") is not None:
            self.grad_scaler.load_state_dict(ck["grad_scaler_state"])
        if self.ema_decay > 0:  # the average has absorbed the non-finite weights as well
            try:
                e = torch.load(path[:-4] + "_ema.pth", map_location="cpu", weights_only=False)
                self._ema_init(e["network_weights"])
                self._ema_updates = int(e.get("ema_updates", 0))
            except Exception:
                self._ema, self._ema_updates = None, 0
        self._rollbacks += 1
        self.initial_lr *= 0.5
        self.lr_scheduler.initial_lr = self.initial_lr
        self.print_to_log_file(f"ROLLBACK {self._rollbacks}/{self.rollback_max}: weights not finite at the end of epoch "
                               f"{self.current_epoch}; restored weights, optimizer and EMA from {path} (saved at epoch "
                               f"{ck.get('current_epoch')}); learning rate halved to {self.initial_lr:g}")

    def configure_optimizers(self):
        optimizer, scheduler = super().configure_optimizers()
        warm = int(os.environ.get("SHEET_WARMUP", 0))
        if warm > 0:
            scheduler = WarmupPolyLRScheduler(optimizer, self.initial_lr, self.num_epochs, warm)
            self.print_to_log_file(f"LR: linear warm-up over {warm} epochs, then poly decay to epoch {self.num_epochs}")
        return optimizer, scheduler

    # --- pretrained encoder -------------------------------------------------
    def _load_pretrained(self):
        path = os.environ.get("SHEET_PRETRAINED")
        if not path:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt
        for key in ("network_weights", "state_dict", "model", "network"):
            if isinstance(state, dict) and key in state and isinstance(state[key], dict):
                state = state[key]
        net = self.network.module if hasattr(self.network, "module") else self.network
        if hasattr(net, "_orig_mod"):
            net = net._orig_mod
        target = net.net if isinstance(net, _AuxWrapper) else net
        own = target.state_dict()
        loaded, skipped = {}, []
        for k, v in state.items():
            kk = k
            for prefix in ("module.", "_orig_mod.", "net."):
                if kk.startswith(prefix):
                    kk = kk[len(prefix):]
            if not kk.startswith("encoder."):
                continue
            if kk in own and own[kk].shape == v.shape:
                loaded[kk] = v
            else:
                skipped.append(kk)
        enc_total = sum(1 for k in own if k.startswith("encoder."))
        own.update(loaded)
        target.load_state_dict(own)
        self.print_to_log_file(
            f"Pretrained encoder from {path}: loaded {len(loaded)}/{enc_total} encoder tensors, "
            f"skipped {len(skipped)} (shape/name mismatch): {skipped[:8]}")
        if len(loaded) < 0.9 * enc_total:
            raise RuntimeError("Pretrained encoder coverage below 90%; architecture mismatch")

    def _load_full_checkpoint(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        net = self.network.module if hasattr(self.network, "module") else self.network
        if hasattr(net, "_orig_mod"):
            net = net._orig_mod
        net.load_state_dict(ckpt["network_weights"], strict=True)
        self.print_to_log_file(f"Initialised all network weights from {path} "
                               f"(saved at epoch {ckpt.get('current_epoch')})")

    def initialize(self):
        super().initialize()
        if os.environ.get("SHEET_PRETRAINED") and not getattr(self, "_pretrained_done", False):
            self._load_pretrained()
            self._pretrained_done = True
        if os.environ.get("SHEET_INIT_CKPT") and not getattr(self, "_init_ckpt_done", False):
            self._load_full_checkpoint(os.environ["SHEET_INIT_CKPT"])
            self._init_ckpt_done = True


class nnUNetTrainerSheetSSL(nnUNetTrainerSheetBase):
    def initialize(self):
        if not (os.environ.get("SHEET_PRETRAINED") or os.environ.get("SHEET_INIT_CKPT")):
            raise RuntimeError("Arm B/C needs SHEET_PRETRAINED (or SHEET_INIT_CKPT to continue a run)")
        super().initialize()


def _aux_terms(o0, skel, known, dist_t, dvalid, nvalid, normal_t):
    """Skeleton recall, distance L1 and sign-free normal loss on the level-0 output.

    o0: (B, 2+4, ...) logits; normal_t: (B, 3, ...); every other target: (B, ...)."""
    prob_fg = torch.softmax(o0[:, :N_SEG], 1)[:, 1]
    skel = skel * known
    l_skel = 1 - (prob_fg * skel).sum() / skel.sum().clamp_min(1.0)
    dist = torch.sigmoid(o0[:, N_SEG])
    l_dist = ((dist - dist_t).abs() * dvalid).sum() / dvalid.sum().clamp_min(1.0)
    n_pred = F.normalize(o0[:, N_SEG + 1:N_SEG + 4], dim=1, eps=1e-6)
    cos2 = (n_pred * normal_t).sum(1) ** 2
    l_norm = ((1 - cos2) * nvalid).sum() / nvalid.sum().clamp_min(1.0)
    return l_skel, l_dist, l_norm


class _SheetGeoLoss(nn.Module):
    def __init__(self, base: nn.Module, lambdas, ignore_label: int = 2):
        super().__init__()
        self.base = base
        self.l_skel, self.l_dist, self.l_norm = lambdas
        self.ignore = ignore_label
        self.skel_factor = 1.0  # set per epoch by the trainer (warm-up)
        self.last = {}

    def forward(self, output, target):
        outs = output if isinstance(output, (list, tuple)) else [output]
        tgts = target if isinstance(target, (list, tuple)) else [target]
        seg_outs = [o[:, :N_SEG] for o in outs]
        seg_tgts = [t[:, :1] for t in tgts]
        if not isinstance(output, (list, tuple)):
            seg_outs, seg_tgts = seg_outs[0], seg_tgts[0]
        loss = self.base(seg_outs, seg_tgts)
        o0, t0 = outs[0], tgts[0]
        if t0.shape[1] == 1:  # validation batches carry plain labels
            return loss
        o0 = o0.float()
        t0 = t0.float()
        known = (t0[:, 0] != self.ignore).float()
        l_skel, l_dist, l_norm = _aux_terms(o0, t0[:, 1], known, t0[:, 2], t0[:, 3], t0[:, 4], t0[:, 5:8])
        return loss + self._weighted(l_skel, l_dist, l_norm)

    def _weighted(self, l_skel, l_dist, l_norm):
        self.last = {"skel": float(l_skel.detach()), "dist": float(l_dist.detach()),
                     "norm": float(l_norm.detach())}
        return self.skel_factor * self.l_skel * l_skel + self.l_dist * l_dist + self.l_norm * l_norm


class _SheetGeoLossGPU(_SheetGeoLoss):
    """Same terms, but the targets are computed from the plain level-0 label on the GPU."""

    def forward(self, output, target):
        outs = output if isinstance(output, (list, tuple)) else [output]
        seg_outs = [o[:, :N_SEG] for o in outs]
        loss = self.base(seg_outs if isinstance(output, (list, tuple)) else seg_outs[0], target)
        o0 = outs[0]
        if o0.shape[1] < N_SEG + N_AUX:  # eval mode: the wrapper hides the auxiliary channels
            return loss
        t0 = (target[0] if isinstance(target, (list, tuple)) else target)[:, :1]
        t = sheet_targets_torch.sheet_targets(t0)
        o0 = o0.float()
        l_skel, l_dist, l_norm = _aux_terms(o0, t["skeleton"][:, 0], t["known"][:, 0], t["distance"][:, 0],
                                            t["distance_valid"][:, 0], t["normal_valid"][:, 0], t["normal"])
        return loss + self._weighted(l_skel, l_dist, l_norm)


class nnUNetTrainerSheetGeo(nnUNetTrainerSheetSSL):
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        net = nnUNetTrainer.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels,
            num_output_channels + N_AUX, enable_deep_supervision)
        return _AuxWrapper(net, num_output_channels)

    def _build_loss(self):
        base = super()._build_loss()
        lambdas = _env_float_list("SHEET_LAMBDAS", (1.0, 0.5, 0.2))
        return _SheetGeoLoss(base, lambdas, self.label_manager.ignore_label)

    def _load_full_checkpoint(self, path):
        """Start the auxiliary-head network from a plain (2-output) checkpoint: every tensor is copied; the output
        layers, which here carry 4 extra channels, receive the trained segmentation channels and keep a fresh
        initialisation for the auxiliary ones."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        net = self._plain_network()
        target = net.net if isinstance(net, _AuxWrapper) else net
        own = target.state_dict()
        full, partial = 0, []
        for k, v in ckpt["network_weights"].items():
            kk = k[4:] if k.startswith("net.") else k
            if kk not in own:
                raise KeyError(f"checkpoint tensor {k} has no counterpart in the auxiliary-head network")
            if own[kk].shape == v.shape:
                own[kk].copy_(v)
                full += 1
            elif own[kk].shape[1:] == v.shape[1:] and own[kk].shape[0] > v.shape[0]:
                own[kk][: v.shape[0]].copy_(v)
                partial.append(kk)
            else:
                raise ValueError(f"shape mismatch for {k}: {tuple(v.shape)} vs {tuple(own[kk].shape)}")
        target.load_state_dict(own, strict=True)
        self.print_to_log_file(f"Initialised from {path} (epoch {ckpt.get('current_epoch')}): {full} tensors copied, "
                               f"{len(partial)} output layers extended with auxiliary channels: {partial[:4]}")

    @staticmethod
    def get_training_transforms(*args, **kwargs):
        compose = nnUNetTrainer.get_training_transforms(*args, **kwargs)
        ts = compose.transforms
        idx = next((i for i, t in enumerate(ts) if type(t).__name__ == "DownsampleSegForDSTransform"), len(ts))
        ts.insert(idx, _SheetTargetTransform())
        return compose

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        warm = float(os.environ.get("SHEET_SKEL_WARMUP", 0))
        if hasattr(self.loss, "skel_factor"):
            self.loss.skel_factor = 1.0 if warm <= 0 else min(1.0, self.current_epoch / warm)

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        last = getattr(self.loss, "last", {})
        if last:
            self.print_to_log_file("aux losses (last batch): " + ", ".join(f"{k}={v:.4f}" for k, v in last.items()))


class nnUNetTrainerSheetGeoFast(nnUNetTrainerSheetGeo):
    """Arm C with GPU-computed auxiliary targets: stock nnU-Net data loading and speed."""

    def _build_loss(self):
        base = nnUNetTrainer._build_loss(self)
        lambdas = _env_float_list("SHEET_LAMBDAS", (1.0, 0.5, 0.2))
        return _SheetGeoLossGPU(base, lambdas, self.label_manager.ignore_label)

    @staticmethod
    def get_training_transforms(*args, **kwargs):
        return nnUNetTrainer.get_training_transforms(*args, **kwargs)


class nnUNetTrainerSheetGeoScratch(nnUNetTrainerSheetGeo):
    """C without pretraining (only used if B shows no gain, to isolate methods 2-3)."""

    def initialize(self):
        nnUNetTrainerSheetBase.initialize(self)

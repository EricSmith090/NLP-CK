# -*- coding: utf-8 -*-
"""Mid-epoch checkpoints and exact-position resume for PaddleOCR training.

PaddleOCR only saves at the end of an epoch. On a shared laptop a restart in the
middle of a 1-hour epoch loses everything, so ``02_code/train.py`` installs this:

* every ``save_every`` optimizer steps, the model, optimizer (with its LR scheduler),
  AMP loss scale and position (epoch, batches done in that epoch, global step) are
  written to one of two slots ``<save_model_dir>/resume_a`` / ``resume_b``. The file
  ``resume.txt`` then names the finished slot (``os.replace``, so a crash while
  saving keeps the previous slot valid).
* ``--resume`` loads the slot named in ``resume.txt`` through PaddleOCR's own
  ``Global.checkpoints`` and skips the batches of that epoch already trained.

The batch order is reproduced because both samplers are deterministic: BudgetSampler
builds epoch ``e`` from ``seed + e`` and MultiScaleSampler uses ``Global.seed``.
Random augmentation (RecAug) does not replay the same draws after a resume.
"""
from __future__ import annotations

import os
import pickle
import platform
from pathlib import Path

import paddle

SLOTS = ("resume_a", "resume_b")
POINTER = "resume.txt"
PREFIX = "model"


def read_pointer(save_dir: Path) -> dict | None:
    """Position stored by the last finished save, or None."""
    p = Path(save_dir) / POINTER
    if not p.exists():
        return None
    slot = p.read_text(encoding="utf-8").strip()
    states = Path(save_dir) / slot / f"{PREFIX}.states"
    with open(states, "rb") as f:
        st = pickle.load(f)
    st["prefix"] = str(Path(save_dir) / slot / PREFIX)
    return st


class SkippingBatchSampler:
    """Wraps the train batch sampler: skips already-trained batches after a resume and
    yields exactly the batches ``program.train`` would train (Windows drops the last)."""

    def __init__(self, inner, epoch: int, skip: int):
        self.inner = inner
        # BudgetSampler's batch count changes a little per epoch, but program.train computes
        # max_iter once from len(). Fix the length to the count of a fresh sampler (its
        # epoch-0 batches): the same in an uninterrupted and in a resumed process.
        self.n = len(inner)
        self.limit = self.n - 1 if platform.system() == "Windows" else self.n
        self.epoch = epoch - 1          # 1-based epoch of the next __iter__ = self.epoch + 1
        self.skip = skip
        self.done_in_epoch = 0
        if hasattr(inner, "epoch") and hasattr(inner, "_build"):
            inner.epoch = epoch - 1     # BudgetSampler builds batches for epoch index epoch-1

    def __len__(self):
        return self.n

    def set_epoch(self, epoch):
        if hasattr(self.inner, "set_epoch"):
            self.inner.set_epoch(epoch)

    def __iter__(self):
        skip, self.skip = self.skip, 0
        self.epoch += 1
        self.done_in_epoch = skip
        for k, batch in enumerate(self.inner):
            if k >= self.limit:
                break
            if k >= skip:
                yield batch


def seeded_dataset(base, seed: int):
    """``base`` (a PaddleOCR SimpleDataSet subclass) whose train line order is drawn with
    ``seed``. PaddleOCR builds the train set with seed=None, i.e. ``random.seed(None)``
    (OS entropy), so every process sees a different order and a resumed run would skip
    the wrong lines. Only the two order draws are pinned; ``self.seed`` stays None, so
    MultiScaleSampler keeps its per-epoch shuffling."""

    class Seeded(base):
        def _pinned(self, fn, *a):
            old, self.seed = self.seed, (seed if self.seed is None else self.seed)
            try:
                return fn(self, *a)
            finally:
                self.seed = old

        def get_image_info_list(self, file_list, ratio_list):
            return self._pinned(base.get_image_info_list, file_list, ratio_list)

        def shuffle_data_random(self):
            return self._pinned(base.shuffle_data_random)

    Seeded.__name__ = Seeded.__qualname__ = base.__name__
    return Seeded


def install(program, save_every: int, resume: dict | None, stop_after: int | None = None):
    """Wrap ``program.train`` so that it saves every ``save_every`` steps."""
    orig_train = program.train

    def train(config, train_dataloader, valid_dataloader, device, model, loss_class,
              optimizer, lr_scheduler, post_process_class, eval_class, pre_best_model_dict,
              logger, *args, **kwargs):
        save_dir = Path(config["Global"]["save_model_dir"])
        # tools/train.py passes (..., logger, step_pre_epoch, vdl_writer, scaler, ...)
        scaler = args[2] if len(args) > 2 else kwargs.get("scaler")
        start_epoch = pre_best_model_dict.get("start_epoch", 1)
        sampler = SkippingBatchSampler(train_dataloader.batch_sampler, start_epoch,
                                       resume["done_in_epoch"] if resume else 0)
        train_dataloader.batch_sampler = sampler
        state = {"global_step": pre_best_model_dict.get("global_step", 0)}

        if resume:
            if scaler is not None and resume.get("scaler"):
                scaler.load_state_dict(resume["scaler"])
            logger.info(f"m5 resume: epoch {start_epoch}, skip {resume['done_in_epoch']} "
                        f"batches, global_step {state['global_step']}, lr {optimizer.get_lr():.6f}")

        def save():
            slot_ptr = save_dir / POINTER
            last = slot_ptr.read_text(encoding="utf-8").strip() if slot_ptr.exists() else SLOTS[1]
            slot = SLOTS[0] if last == SLOTS[1] else SLOTS[1]
            d = save_dir / slot
            d.mkdir(parents=True, exist_ok=True)
            paddle.save(model.state_dict(), str(d / f"{PREFIX}.pdparams"))
            paddle.save(optimizer.state_dict(), str(d / f"{PREFIX}.pdopt"))
            info = {
                # PaddleOCR's load_model() resumes at states["epoch"] + 1
                "epoch": sampler.epoch - 1,
                "best_model_dict": {"global_step": state["global_step"]},
                "global_step": state["global_step"],
                "m5_epoch": sampler.epoch,
                "done_in_epoch": sampler.done_in_epoch,
                "scaler": scaler.state_dict() if scaler is not None else None,
            }
            with open(d / f"{PREFIX}.states", "wb") as f:
                pickle.dump(info, f, protocol=2)
            tmp = save_dir / (POINTER + ".tmp")
            tmp.write_text(slot, encoding="utf-8")
            os.replace(tmp, slot_ptr)
            logger.info(f"m5 save: {d} (epoch {sampler.epoch}, {sampler.done_in_epoch} "
                        f"batches done, global_step {state['global_step']})")

        orig_step = lr_scheduler.step

        def step(*a, **k):
            orig_step(*a, **k)
            state["global_step"] += 1
            sampler.done_in_epoch += 1
            if save_every and state["global_step"] % save_every == 0:
                save()
            if stop_after and state["global_step"] >= stop_after:
                save()
                raise SystemExit(f"m5: stopped after step {state['global_step']} (test)")

        lr_scheduler.step = step
        return orig_train(config, train_dataloader, valid_dataloader, device, model, loss_class,
                          optimizer, lr_scheduler, post_process_class, eval_class,
                          pre_best_model_dict, logger, *args, **kwargs)

    program.train = train

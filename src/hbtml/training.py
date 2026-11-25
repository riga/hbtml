"""
Training infrastructure: devices, checkpoints, accuracies and progress logging.
"""

from __future__ import annotations

__all__ = [
    "EMA",
    "TrainingLogger",
    "class_accuracies",
    "create_run_name",
    "load_model",
    "profiling",
    "save_checkpoint",
    "setup_devices",
    "stop_on_interrupt",
    "train",
]

import contextlib
import copy
import datetime as dt
import itertools
import os
import sys
import time

import torch
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from torch.utils.tensorboard import SummaryWriter

from hbtml._types import Any, Callable, Iterator, Protocol, Self, Sequence, cast
from hbtml.samplers import MultiSampler, leaf_weight
from hbtml.schedulers import LRScheduler
from hbtml.util import DotDict, encode_value


def setup_devices(
    seed: int | None = None,
    use_gpu: bool = True,
) -> tuple[torch.device, torch.device, torch.Generator, torch.Generator]:
    """
    Returns the device for storing data, always the cpu, the one for computations, a gpu when available and *use_gpu*
    is set, and a random generator on each of them, seeded with *seed* when given.
    """
    gpu_device_name = None
    if use_gpu:
        if torch.cuda.is_available():
            gpu_device_name = "cuda"
        elif torch.mps.is_available():
            gpu_device_name = "mps"
    data_device = torch.device("cpu")
    compute_device = torch.device(gpu_device_name or "cpu")

    data_generator = torch.Generator(device=data_device)
    compute_generator = torch.Generator(device=compute_device)
    if seed is not None:
        data_generator.manual_seed(seed)
        compute_generator.manual_seed(seed)

    return data_device, compute_device, data_generator, compute_generator


def create_run_name(fragments: Sequence[tuple[str, Any]] | dict[str, Any], timestamp: bool | str = True) -> str:
    """
    Returns a run name from *fragments* of (prefix, value) pairs, encoded with `encode_value` and separated by "__",
    followed by the current date and time.
    """
    if isinstance(fragments, dict):
        fragments = list(fragments.items())
    parts = [f"{prefix}{encode_value(value)}" for prefix, value in fragments if value is not None]
    if timestamp:
        parts.append(timestamp if isinstance(timestamp, str) else dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    return "__".join(parts)


def save_checkpoint(path: str, checkpoint: dict[str, Any]) -> None:
    """
    Saves the *checkpoint* data to *path*, creating its directory if needed.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(checkpoint, path)


def load_model[M: torch.nn.Module](
    path: str,
    model_cls: type[M],
    device: torch.device | str = "cpu",
) -> tuple[M, dict[str, Any]]:
    """
    Returns a *model_cls* instance built from the `model_kwargs` of the checkpoint at *path* with its weights loaded,
    in eval mode on *device*, and the full checkpoint.
    """
    checkpoint = torch.load(path, map_location=device)
    with torch.device(device):
        model = model_cls(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), checkpoint


def class_accuracies(logits: torch.Tensor, labels: torch.Tensor, n_classes: int) -> list[float]:
    """
    Returns the fraction of correctly classified events per class label in a batch.
    """
    pred = logits.argmax(dim=1)
    return torch.stack([(pred[labels == label] == label).float().mean() for label in range(n_classes)]).tolist()


def map_feature_keys(
    features: Sequence[torch.Tensor | None],
    keys: Sequence[str],
    device: torch.device | None = None,
) -> dict[str, torch.Tensor | None]:
    """
    Maps a sequence of feature tensors to a dictionary keyed by *keys*, moving them to *device* if specified.
    """
    to_device = lambda f: f if device is None else f.to(device)
    return {
        key: None if feat is None else to_device(feat)  # type: ignore[misc]
        for key, feat in itertools.zip_longest(keys, features[:len(keys)], fillvalue=None)
    }


@contextlib.contextmanager
def stop_on_interrupt(
    prompt: str = "interrupted, enter 's' to stop and save, anything else to abort: ",
) -> Iterator[None]:
    """
    Suppresses a KeyboardInterrupt in the context when the following input is "s", and re-raises it otherwise.
    """
    try:
        yield
    except KeyboardInterrupt:
        try:
            answer = input(f"\n{prompt}")
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer.strip().lower() != "s":
            raise


class ValidModel(Protocol):
    """
    Protocol for models that can be validated with the `validate` function.
    """

    n_out: int

    def __call__(self, *args: torch.Tensor) -> torch.Tensor: ...

    def eval(self) -> Self: ...


class EMA:
    """
    Exponential moving average of the weights of a *model*, kept in a separate copy `model` in eval mode, with the
    decay ramped up as min(*decay*, (1 + step) / (10 + step)). Create it before compiling *model*, and compile the copy
    separately if needed.
    """

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        super().__init__()

        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay

        # floating point tensors to average, and others (e.g. counters) to copy, in the same order for both models
        tensors = lambda m: [*m.parameters(), *m.buffers()]
        pairs = list(zip(tensors(self.model), tensors(model)))
        self.float_tensors = [p for p in pairs if p[0].is_floating_point()]
        self.other_tensors = [p for p in pairs if not p[0].is_floating_point()]

    @torch.no_grad()
    def update(self, step: int) -> None:
        decay = min(self.decay, (1 + step) / (10 + step))
        if self.float_tensors:
            ema_tensors, model_tensors = zip(*self.float_tensors)
            torch._foreach_lerp_(ema_tensors, model_tensors, 1.0 - decay)
        for t_ema, t in self.other_tensors:
            t_ema.copy_(t)


AMP_DTYPES: dict[str, torch.dtype] = {"bf16": torch.bfloat16, "fp16": torch.float16}


def autocast(amp: str, device: torch.device) -> contextlib.AbstractContextManager:
    """
    Returns an autocast context for the *amp* mode ("none", "bf16" or "fp16") on *device*.
    """
    if amp == "none":
        return contextlib.nullcontext()
    if amp not in AMP_DTYPES:
        raise ValueError(f"unknown amp mode '{amp}', expected none or one of {list(AMP_DTYPES)}")
    return torch.autocast(device_type=device.type, dtype=AMP_DTYPES[amp])


def validate(
    model: ValidModel,
    sampler: MultiSampler,
    sampler_keys: Sequence[str],
    loss_fn: torch.nn.Module,
    batch_size: int,
    device: torch.device,
    on_batch: Callable[[], None] | None = None,
    amp: str = "none",
) -> tuple[float, list[float]]:
    """
    Returns the loss and per-class accuracies on all events of a *sampler* with events weighted such that the
    composition matches that of training batches. *on_batch* is called after each batch. *amp* is the autocast mode,
    see `autocast`.
    """
    # compute weighted loss and per-class accuracies iteratively, with events weighted per leaf process
    n_classes = model.n_out
    loss_sum = 0.0
    correct = [0.0] * n_classes
    total = [0.0] * n_classes
    model.eval()
    with torch.no_grad():
        sampler.reset()
        for sampler_indices, (labels, _, *features) in sampler.iter_flat(batch_size):
            labels = labels.to(device)
            features_ = map_feature_keys(features, sampler_keys, device=device)

            with autocast(amp, device):
                logits = model(**features_).float()

            weight = leaf_weight(sampler, *sampler_indices)
            loss_sum += loss_fn(logits, labels).sum().item() * weight

            i_class = sampler_indices[0]
            correct[i_class] += (logits.argmax(dim=1) == labels).sum().item() * weight
            total[i_class] += len(labels) * weight

            if on_batch is not None:
                on_batch()

    return loss_sum, [(c / t if t != 0 else 0.0) for c, t in zip(correct, total)]


def train(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    loss_fn: torch.nn.Module,
    train_sampler: MultiSampler,
    valid_sampler: MultiSampler,
    sampler_keys: Sequence[str],
    class_names: Sequence[str],
    device: torch.device,
    generators: dict[str, torch.Generator],
    batch_size: int,
    valid_batch_size: int,
    max_grad_norm: float,
    log_every: int,
    validate_every: int,
    stopping_patience: int,
    min_delta: float = 0.0,
    ema: EMA | None = None,
    amp: str = "none",
    max_steps: int = -1,
    writer: SummaryWriter | None = None,
    profile: bool = False,
    handle_interrupt: bool = True,
) -> DotDict[str, Any]:
    """
    Trains *model* with batches of *train_sampler* and validates it every *validate_every* steps, passing the valid loss
    to `scheduler.observe`. After the scheduler warmup, any valid loss below the best one marks a new best state, while
    only an improvement by more than *min_delta* counts as significant. Once the scheduler is ended, training stops
    after *stopping_patience* validations without a significant improvement, counted from the later of the last
    significant improvement and reaching the end, or after *max_steps* when positive.
    With an *ema*, it is updated after each step and its model is validated instead, with its weights stored as the best
    model state, and the raw weights (matching the optimizer state) as `train_model`, which is None otherwise.
    *amp* enables mixed precision via autocast ("bf16" or "fp16", the latter with dynamic loss scaling).
    Returns the best state with loss, step and copies of the model, optimizer, scheduler and *generators* states, the
    latter three being None when no best state was found. With *profile*, a few train steps after a warmup are profiled,
    see `profiling`, with the trace saved in the log directory of *writer* if given.
    """
    # loss scaling for fp16 (disabled otherwise, then all calls are pass-throughs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp == "fp16")

    best: DotDict[str, Any] = DotDict(
        loss=float("inf"),
        step=-1,
        model=None,
        train_model=None,
        optimizer=None,
        scheduler=None,
        generators=None,
    )

    # number of validation batches, as validated per leaf sampler
    n_valid_batches = valid_sampler.n_batches_flat(valid_batch_size)

    # reference loss and step of the last significant improvement, for early stopping
    ref_loss, ref_step = float("inf"), -1

    # model to validate and to store as the best state
    valid_model = model if ema is None else ema.model

    step = 0
    min_scale_step = -1
    interrupt_ctx = stop_on_interrupt() if handle_interrupt else contextlib.nullcontext()
    profiler_ctx = (
        profiling(
            device=device,
            trace_path=None if writer is None else os.path.join(writer.log_dir, "profile_trace.json"),
            summary=writer is not None,
            schedule=torch.profiler.schedule(wait=2, warmup=2, active=5, repeat=1),
        )
        if profile
        else contextlib.nullcontext(None)
    )
    with (
        interrupt_ctx,
        profiler_ctx as profiler,
        TrainingLogger(writer, class_names, validate_every, batch_size) as logger,
    ):
        train_sampler.reset()
        for labels, _, *features in train_sampler.iter(batch_size):
            # move data to compute device
            labels = labels.to(device)
            features_ = map_feature_keys(features, sampler_keys, device=device)

            # train step
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with autocast(amp, device):
                logits = model(**features_).float()
            loss = loss_fn(logits, labels).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update(step)
            step += 1  # ruff: ignore[enumerate-for-loop]
            logger.advance()
            if profiler is not None:
                profiler.step()
            lr = optimizer.param_groups[0]["lr"]

            # logging
            if step % log_every == 0:
                logger.log_train(step, loss.item(), class_accuracies(logits, labels, len(class_names)), lr)

            # validation
            if step % validate_every == 0:
                with logger.validation(n_valid_batches, valid_batch_size) as on_batch:
                    valid_loss, valid_accs = validate(
                        cast(ValidModel, valid_model),
                        valid_sampler,
                        sampler_keys,
                        loss_fn,
                        valid_batch_size,
                        device,
                        on_batch,
                        amp=amp,
                    )
                scheduler.observe(valid_loss)
                if min_scale_step < 0 and scheduler.ended:
                    min_scale_step = step

                # track the best state after warmup (any improvement), and decide about early stopping only at the min
                # lr scale (significant improvements only)
                is_best, stop = False, False
                if not scheduler.in_warmup:
                    if valid_loss < best.loss:
                        is_best = True
                        best = DotDict(
                            loss=valid_loss,
                            step=step,
                            model=copy.deepcopy(valid_model.state_dict()),
                            train_model=None if ema is None else copy.deepcopy(model.state_dict()),
                            optimizer=copy.deepcopy(optimizer.state_dict()),
                            scheduler=copy.deepcopy(scheduler.state_dict()),
                            generators={name: gen.get_state() for name, gen in generators.items()},
                        )
                    if valid_loss < ref_loss - min_delta:
                        ref_loss, ref_step = valid_loss, step
                    elif min_scale_step >= 0:
                        stop = step - max(ref_step, min_scale_step) >= stopping_patience * validate_every

                logger.log_validation(step, valid_loss, valid_accs, lr, is_best)
                if stop:
                    logger.message(
                        f"no significant improvement within {min_delta=} since step [bold]{ref_step}[/], stop training",
                    )
                    break

            # check for max steps
            if max_steps > 0 and step >= max_steps:
                logger.message(f"reached max steps [bold]{max_steps}[/], stop training")
                break

    return best


@contextlib.contextmanager
def profiling(
    *,
    device: torch.device | str = "cpu",
    summary: bool = True,
    trace_path: str | None = None,
    record_shapes: bool = True,
    profile_memory: bool = True,
    with_stack: bool = True,
    **kwargs: Any,
) -> Iterator[torch.profiler.profile]:
    """
    Profiles the context on the cpu plus the gpu of *device* (cuda or mps), yielding the profiler, e.g. for `step()`
    calls with a *schedule* in *kwargs*. Prints a summary of the most expensive operators grouped by call stack and
    exports a chrome trace to *trace_path*, to be viewed with ui.perfetto.dev. The torch profiler has no mps activity,
    so for mps, each operation is synchronized such that cpu times include gpu times, and os signposts are emitted for
    Instruments.
    """
    if not summary and not trace_path:
        raise ValueError("either summary or trace_path must be specified for profiling")

    device_type = torch.device(device).type
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device_type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    elif device_type not in {"cpu", "mps"}:
        raise ValueError(f"unsupported device '{device}' for profiling")

    def on_trace_ready(prof: torch.profiler.profile) -> None:
        if summary:
            sort_by = "self_cuda_time_total" if device_type == "cuda" else "self_cpu_time_total"
            group_by_stack_n = 5 if with_stack else 0
            print(prof.key_averages(group_by_stack_n=group_by_stack_n).table(sort_by=sort_by, row_limit=20))
        if trace_path:
            path = os.path.abspath(os.path.expandvars(os.path.expanduser(trace_path)))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            prof.export_chrome_trace(path)

    # with a schedule, the trace is reported as soon as the active steps are recorded, otherwise when exiting
    with (
        torch.profiler.profile(
            activities=activities,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=with_stack,
            on_trace_ready=on_trace_ready,
            **kwargs,
        ) as prof,
        torch.mps.profiler.profile(wait_until_completed=True) if device_type == "mps" else contextlib.nullcontext(),
    ):
        yield prof


class TrainingLogger:
    """
    Progress display and tensorboard logging of a training, with one bar for the steps until the next validation, a
    transient one during validations, and one summary line per validation. Nothing is logged to tensorboard when
    *writer* is None.
    """

    def __init__(
        self,
        writer: SummaryWriter | None,
        class_names: Sequence[str],
        validate_every: int,
        batch_size: int,
    ) -> None:
        self.writer = writer
        self.class_names = list(class_names)
        self.console = Console()
        self.progress = Progress(
            TextColumn("[bold]{task.description:<5}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("(@{task.fields[batch_size]})"),
            TimeElapsedColumn(),
            TextColumn("{task.fields[info]}"),
            console=self.console,
            transient=True,
        )
        self.train_task = self.progress.add_task("train", total=validate_every, batch_size=batch_size, info="")
        # train losses logged since the last validation
        self.recent_losses: list[float] = []
        # start times of the training and of the current interval between validations
        self.start = self.interval_start = time.perf_counter()

    def __enter__(self) -> TrainingLogger:
        self.start = self.interval_start = time.perf_counter()
        self.progress.start()

        # pause the live display during breakpoint() calls, e.g. with PYTHONBREAKPOINT=IPython.embed
        orig_hook = self._orig_breakpointhook = sys.breakpointhook

        def breakpointhook(*args: Any, **kwargs: Any) -> None:
            # call the original hook from a frame with the namespace of the caller of breakpoint(), as shells attach
            # to the frame calling them, which would otherwise be this one (changes to locals are not written back)
            frame = sys._getframe(1)
            ns = {**frame.f_locals, "__hbtml_hook": orig_hook, "__hbtml_args": args, "__hbtml_kwargs": kwargs}
            self.progress.stop()
            try:
                exec("__hbtml_hook(*__hbtml_args, **__hbtml_kwargs)", frame.f_globals, ns)
            finally:
                self.progress.start()

        sys.breakpointhook = breakpointhook

        return self

    def __exit__(self, *args: Any) -> None:
        sys.breakpointhook = self._orig_breakpointhook
        self.progress.stop()

    def advance(self) -> None:
        self.progress.advance(self.train_task)

    def log_train(self, step: int, loss: float, accs: list[float], lr: float) -> None:
        self.recent_losses.append(loss)
        self.progress.update(self.train_task, info=f"step {step} · loss {loss:.4f} · lr {lr:.1e}")
        if self.writer is not None:
            self.writer.add_scalar("train/loss", loss, step)
            self.writer.add_scalar("train/lr", lr, step)
            for name, acc in zip(self.class_names, accs):
                self.writer.add_scalar(f"train/acc_{name}", acc, step)

    @contextlib.contextmanager
    def validation(self, n_batches: int, batch_size: int) -> Iterator[Callable[[], None]]:
        """
        Shows a validation bar over *n_batches* of *batch_size* while the context is active, yielding a callback to
        advance it by one.
        """
        task = self.progress.add_task("valid", total=n_batches, batch_size=batch_size, info="")
        try:
            yield lambda: self.progress.advance(task)
        finally:
            self.progress.remove_task(task)

    def log_validation(self, step: int, loss: float, accs: list[float], lr: float, is_best: bool) -> None:
        # tensorboard
        if self.writer is not None:
            self.writer.add_scalar("valid/loss", loss, step)
            for name, acc in zip(self.class_names, accs):
                self.writer.add_scalar(f"valid/acc_{name}", acc, step)

        # summary line, with the mean of the train losses logged since the last validation
        train_loss = sum(self.recent_losses) / len(self.recent_losses) if self.recent_losses else float("nan")
        self.recent_losses.clear()
        # relative gap of valid w.r.t. train loss, positive when overtraining
        gap = 100 * (loss - train_loss) / train_loss if train_loss else float("nan")
        gap_styles = [
            (2.5, "green"),
            (5, "bold green"),
            (7.5, "yellow"),
            (10, "bold yellow"),
            (15, "red"),
            (20, "bold red"),
        ]
        gap_color = next((s for t, s in gap_styles if abs(gap) <= t), "bright_red")
        now = time.perf_counter()
        total, delta, self.interval_start = now - self.start, now - self.interval_start, now
        hours, rest = divmod(int(total), 3600)
        total_str = (f"{hours:02d}:" if hours else "") + "{:02d}:{:02d}".format(*divmod(rest, 60))
        parts = [
            f"[dim]step[/] [bold]{step:>6}[/]",
            f"train [bold cyan]{train_loss:.4f}[/]",
            f"valid [bold {'green' if is_best else 'cyan'}]{loss:.4f}[/]",
            f"[dim]Δ[/] [{gap_color}]{gap:+5.1f}%[/]",
            "[dim]acc[/] " + " ".join(f"{name} [magenta]{acc:.3f}[/]" for name, acc in zip(self.class_names, accs)),
            f"[dim]lr[/] [bold cyan]{lr:.1e}[/]",
            f"[dim]time[/] {total_str} (+{delta:.1f}s)",
        ]
        if is_best:
            parts.append("[bold green]best[/]")
        self.console.print("  ".join(parts), highlight=False)

        # restart the bar towards the next validation
        self.progress.reset(self.train_task)

    def message(self, text: str) -> None:
        self.console.print(text, highlight=False)

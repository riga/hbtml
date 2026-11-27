"""
Training of a multi-class MLP event classifier with an architecture commonly used in HEP.
"""

from __future__ import annotations

__all__: list[str] = []

import argparse
import os

import rich
import torch
from torch.utils.tensorboard import SummaryWriter

from hbtml._types import Any, Callable, Collection, Literal, Sequence
from hbtml.data import TrainingClass, build_sampler, load_training_data
from hbtml.features import PreprocessGlobal, PreprocessLBN, TrainingFeatures
from hbtml.layers import CategoricalEmbedding, DenseBlock
from hbtml.lbn import LBN
from hbtml.samplers import MultiSampler, print_sampler_tree
from hbtml.schedulers import LRScheduler, PlateauCosineLRScheduler, PlateauLRScheduler
from hbtml.training import (
    EMA,
    create_run_name,
    load_model,
    map_feature_keys,
    save_checkpoint,
    setup_devices,
    train,
)
from hbtml.util import DotDict, get_arg_names, get_default_args, hbtml_path

MODEL_TYPE = os.path.splitext(os.path.basename(__file__))[0]
N_FOLDS = 5


class Model(torch.nn.Module):

    def __init__(
        self,
        *,
        embedding_values: list[list[int]],
        embedding_dim: int,
        layout: Literal["default", "dense"],
        units: list[int],
        activation: str,
        lbn_dim: int,
        lbn_features: Sequence[str],
        batch_norm: bool,
        dropout: float,
        output_dim: int,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()

        if layout not in (known_layouts := ("default", "dense")):
            raise ValueError(f"unknown layout '{layout}', known values: {known_layouts}")
        self.layout = layout

        # preprocessing of input objects to global features
        self.preprocess_global = PreprocessGlobal()
        n_in = self.preprocess_global.n_out

        # embedding
        embedding_values = embedding_values + self.preprocess_global.embedding_values
        self.embedding = CategoricalEmbedding(embedding_values, embedding_dim, generator=generator)
        n_in += embedding_dim

        # optional lbn
        self.lbn_dim = lbn_dim
        if self.lbn_dim > 0:
            self.preprocess_lbn = PreprocessLBN()
            self.lbn = LBN(self.preprocess_lbn.n_out[0], self.lbn_dim, features=lbn_features)
            self.lbn_batch_norm = torch.nn.BatchNorm1d(self.lbn.out_features)
            n_in += self.lbn.out_features

        # define sequential blocks
        self.blocks = torch.nn.ModuleList()
        for i, n_out in enumerate(units):
            block = DenseBlock(
                n_in=n_in,
                n_out=n_out,
                activation=activation,
                batch_norm=batch_norm,
                dropout=dropout,
                generator=generator,
            )
            self.blocks.append(block)
            if layout == "dense":  # ruff: ignore[if-else-block-instead-of-if-exp]
                n_in = (n_in + n_out) if i >= 1 else n_out
            else:
                n_in = n_out

        # output layer, deterministically initialized
        self.head = torch.nn.Linear(n_in, output_dim)
        torch.nn.init.kaiming_uniform_(self.head.weight, a=5**0.5, generator=generator)
        torch.nn.init.zeros_(self.head.bias)

    @property
    def n_out(self) -> int:
        return self.head.out_features

    def standardize(
        self,
        training_classes: Collection[TrainingClass],
        sampler: MultiSampler,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        if log is None:
            log = print

        log("measure global standardization parameters ...")
        self.preprocess_global.standardize(training_classes, sampler, device=device, generator=generator)
        log("standardization done")

    def forward(
        self,
        *,
        objects: torch.Tensor,
        global_cat: torch.Tensor,
    ) -> torch.Tensor:
        # preprocess objects to global features
        cont, global_obj_cat = self.preprocess_global(objects)
        to_concat = [cont]

        # embed, optionally including object categorical features
        cat = global_cat
        if global_obj_cat is not None:
            cat = torch.cat([cat, global_obj_cat], dim=-1)
        cat = self.embedding(cat)
        to_concat.append(cat)

        # optional lbn
        if self.lbn_dim > 0:
            lbn_particles = self.preprocess_lbn(objects)
            lbn_out = self.lbn(lbn_particles)
            lbn_out = self.lbn_batch_norm(lbn_out)
            to_concat.append(lbn_out)

        # define full input
        y = torch.cat(to_concat, dim=-1)

        # pass through sequential blocks
        for i, block in enumerate(self.blocks):
            y_ = block(y)
            if self.layout == "dense":  # ruff: ignore[if-else-block-instead-of-if-exp]
                y = torch.cat([y, y_], dim=-1) if i >= 1 else y_
            else:  # default
                y = y_

        # pass through output layer
        y = self.head(y)

        return y


def train_mlp(
    layout: Literal["default", "dense"] = "default",
    units: Sequence[int] = (128, 128, 128, 128, 128, 128),
    batch_norm: bool = False,
    learning_rate: float = 2e-3,
    weight_decay: float = 0.1,
    lbn_dim: int = 0,
    scheduler_type: str = "plateau_cosine",
    lr_warmup: int = 1_000,
    lr_factor: float = 0.2,
    lr_patience: int = 8,
    t_max: int = 5_000,
    min_lr_scale: float = 1e-3,
    lr_decay_start: int = 18_000,
    ema_decay: float = 0.0,
    amp: str = "none",
    dropout: float = 0.0,
    fold: int = 0,
    seed: int = 1,
    max_steps: int = -1,
    compile_model: bool = True,
    write_checkpoint: bool = True,
    write_tensorboard: bool = True,
    custom_timestamp: str | None = None,
    profile: bool = False,
) -> str | None:
    # training config
    cfg: DotDict[str, DotDict[str, Any]] = DotDict.wrap({
        "general": {
            "seed": seed,
            "compile_model": compile_model,
        },
        "data": {
            "max_files": None,
            "n_folds": N_FOLDS,
            "fold": fold,
            "valid_split": 0.25,
            "channel": None,
        },
        "targets": {
            "hh": {
                "label": 0,
                "sampler_weight": 1,
                "processes": {
                    "hh_kl1": {"weight": 1.0},
                    "hh_kl0": {"weight": 1.0},
                    "hh_kl5": {"weight": 1.0},
                },
            },
            "tt": {
                "label": 1,
                "sampler_weight": 1,
                "processes": {
                    "tt_sl": {"weight": 1.0},
                    "tt_dl": {"weight": 1.0},
                    # "tt_fh": {"weight": 1.0},
                },
            },
            "dy": {
                "label": 2,
                "sampler_weight": 1,
                "processes": {
                    # "dy_ee_0j": {"weight": 1.0},
                    "dy_ee_1j": {"weight": 1.0},
                    "dy_ee_2j": {"weight": 1.0},
                    # "dy_mumu_0j": {"weight": 1.0},
                    "dy_mumu_1j": {"weight": 1.0},
                    "dy_mumu_2j": {"weight": 1.0},
                    # "dy_tautau_0j": {"weight": 1.0},
                    "dy_tautau_1j": {"weight": 1.0},
                    "dy_tautau_2j": {"weight": 1.0},
                },
            },
        },
        "model": {
            "layout": layout,
            "units": list(units),
            "embedding_dim": 4,
            "activation": "gelu",
            "batch_norm": batch_norm,
            "dropout": dropout,
            "lbn_dim": lbn_dim,
            "lbn_features": ["log_e", "log_pt", "eta", "phi", "log_m", "pair_cos"],
        },
        "training": {
            "batch_size": 2048,
            "max_grad_norm": 1.5,
            "max_steps": max_steps,
            "ema_decay": ema_decay,  # disabled if 0
            "amp": amp,  # none, bf16 or fp16
            "log_every": 10,  # in units of training steps
        },
        "validation": {
            "batch_size": 2048,
            "validate_every": 500,  # in units of training steps
            "stopping_patience": 10,  # in units of validation steps
            "min_delta": 3e-5,  # min improvement to reset the stopping patience
        },
        "optimizer": {
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "betas": (0.9, 0.98),
        },
        "scheduler": {
            "type": scheduler_type,
            "warmup": lr_warmup,  # in units of training steps
            "factor": lr_factor,  # plateau only
            "patience": lr_patience,  # in units of validation steps
            "min_delta": 0.0,  # min improvement to reset the plateau patience
            "t_max": t_max,  # in units of training steps, plateau_cosine only
            "decay_start": lr_decay_start,  # max training steps until decay if >= 0, plateau_cosine only
            "min_scale": min_lr_scale,
        },
        "tensorboard": {
            "flush_secs": 10,
        },
    })

    # device and rng setup
    data_device, compute_device, data_generator, compute_generator = setup_devices(cfg.general.seed, use_gpu=True)

    # define training classes that will hold data and feed the samplers
    training_classes = {
        name: TrainingClass(
            name=name,
            label=target.label,
            sampler_weight=target.sampler_weight,
            processes={process_name: dict(opts) for process_name, opts in target.processes.items()},
        )
        for name, target in cfg.targets.items()
    }

    # run name from important parameters (None's are skipped)
    run_name = create_run_name(
        [
            ("", MODEL_TYPE),
            ("FD", cfg.data.fold),
            ("SD", cfg.general.seed),
            ("LO", cfg.model.layout),
            ("UN", cfg.model.units),
            ("AC", cfg.model.activation),
            ("LB", cfg.model.lbn_dim),
            ("BN", cfg.model.batch_norm),
            ("DO", cfg.model.dropout),
            ("LR", cfg.optimizer.learning_rate),
            ("WD", cfg.optimizer.weight_decay),
            ("BS", cfg.training.batch_size),
            ("MS", cfg.training.max_steps if cfg.training.max_steps > 0 else None),
            ("CH", cfg.data.channel or None),
        ],
        timestamp=custom_timestamp or True,
    )
    rich.print(f"run name: [bold]{run_name}[/]")
    print()

    # paths
    writer_path = os.path.join(hbtml_path("HBTML_TENSORBOARD_DIR", "tensorboard"), run_name)
    model_path = os.path.join(hbtml_path("HBTML_MODEL_DIR", "models"), f"{run_name}.pt")
    cache_path = os.path.join(hbtml_path("HBTML_CACHE_DIR", "cache"), MODEL_TYPE)

    # prepare feature extraction
    training_features = TrainingFeatures()

    # load data and extract train and valid splits (based on event number) into the training classes
    load_training_data(
        training_classes.values(),
        training_features,
        n_folds=cfg.data.n_folds,
        train_folds=sorted(set(range(cfg.data.n_folds)) - {cfg.data.fold}),
        valid_split=cfg.data.valid_split,
        generator=data_generator,
        channel=cfg.data.channel,
        device=data_device,
        cache_path=cache_path,
        max_files=cfg.data.max_files,
    )

    # setup samplers
    train_sampler = build_sampler(
        training_classes.values(),
        "train",
        shuffle=True,
        repeat=True,
        generator=data_generator,
    )
    valid_sampler = build_sampler(
        training_classes.values(),
        "valid",
        shuffle=False,
        repeat=False,
        generator=data_generator,
    )
    sampler_keys = list(next(iter(next(iter(training_classes.values())).train_data.values())).inputs.keys())
    print()
    rich.print(f"training split  : [bold]{len(train_sampler):_}[/]")
    rich.print(f"validation split: [bold]{len(valid_sampler):_}[/]")
    rich.print(f"sampling keys   : [bold]{', '.join(sampler_keys)}[/]")
    rich.print(f"batch size      : [bold]{cfg.training.batch_size}[/]")
    print("training sampler:")
    print_sampler_tree(
        train_sampler,
        names={name: list(tc.train_data) for name, tc in training_classes.items()},
        batch_size=cfg.training.batch_size,
    )
    print("")

    # define model, keeping all constructor arguments but the generator to store them in the checkpoint
    model_kwargs: dict[str, Any] = dict(
        **cfg.model,
        embedding_values=training_features.meta().get("global_cat_values", []),
        output_dim=len(training_classes),
    )
    with compute_device:
        model = Model(generator=compute_generator, **model_kwargs)
        model.standardize(training_classes.values(), train_sampler, generator=data_generator)

    # create the ema copy before compiling
    ema = EMA(model, cfg.training.ema_decay) if cfg.training.ema_decay > 0 else None

    # compile the full model (and its ema copy) in place, keeping the objects and their state dict keys
    if cfg.general.compile_model:
        model.compile()
        if ema is not None:
            ema.model.compile()

    # divide parameters into those (not) subject to weight decay
    params_wd: list[torch.nn.parameter.Parameter] = []
    params_no_wd: list[torch.nn.parameter.Parameter] = []
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            use_wd = isinstance(module, torch.nn.Linear) and name == "weight"
            (params_wd if use_wd else params_no_wd).append(param)

    # setup optimizer
    optimizer = torch.optim.AdamW(
        [
            {"name": "wd", "params": params_wd, "weight_decay": cfg.optimizer.weight_decay},
            {"name": "no_wd", "params": params_no_wd, "weight_decay": 0.0},
        ],
        lr=cfg.optimizer.learning_rate,
    )

    # setup scheduler
    scheduler_cls: type[LRScheduler]
    match cfg.scheduler.type:
        case "plateau":
            scheduler_cls = PlateauLRScheduler
        case "plateau_cosine":
            scheduler_cls = PlateauCosineLRScheduler
        case _:
            raise ValueError(f"unknown scheduler type: {cfg.scheduler.type}")
    scheduler_arg_names = get_arg_names(scheduler_cls)
    scheduler = scheduler_cls(
        optimizer=optimizer,
        **{k: v for k, v in cfg.scheduler.items() if k in scheduler_arg_names},
    )

    # define loss
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

    # define tensorboard writer
    writer = None
    if write_tensorboard:
        writer = SummaryWriter(writer_path, **cfg.tensorboard)
        writer.add_custom_scalars({
            "losses": {
                "train vs valid": ["Multiline", ["train/loss", "valid/loss"]],
            },
            "accuracies": {
                name: ["Multiline", [f"train/acc_{name}", f"valid/acc_{name}"]]
                for name in training_classes
            },
        })

    # training loop
    print("starting training loop")
    best = train(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        train_sampler=train_sampler,
        valid_sampler=valid_sampler,
        sampler_keys=sampler_keys,
        class_names=list(training_classes),
        device=compute_device,
        generators={"data": data_generator, "compute": compute_generator},
        batch_size=cfg.training.batch_size,
        valid_batch_size=cfg.validation.batch_size,
        max_grad_norm=cfg.training.max_grad_norm,
        log_every=cfg.training.log_every,
        validate_every=cfg.validation.validate_every,
        stopping_patience=cfg.validation.stopping_patience,
        min_delta=cfg.validation.min_delta,
        ema=ema,
        amp=cfg.training.amp,
        max_steps=cfg.training.max_steps,
        writer=writer,
        profile=profile,
        handle_interrupt=write_checkpoint,
    )

    # nothing to do here if not saving the model
    if not write_checkpoint:
        return None

    # load the best model again
    if best.model is None:
        raise RuntimeError("no best model found, training ended before the first validation after warmup")
    print("")
    print(f"loading best state from step {best.step}")
    model.load_state_dict(best.model)

    # save the checkpoint of the best model, with everything needed to rebuild and evaluate it or resume the training
    # (the config is stored as plain dictionaries so that the checkpoint can be loaded with weights_only)
    checkpoint = {
        "model_kwargs": model_kwargs,
        "model_state": best.model,
        "train_model_state": best.train_model,
        "optimizer_state": best.optimizer,
        "scheduler_state": best.scheduler,
        "generator_states": best.generators,
        "step": best.step,
        "valid_loss": best.loss,
        "config": cfg.unwrap(),
    }
    save_checkpoint(model_path, checkpoint)
    print(f"saved model at {model_path}")

    # load the model again from the checkpoint, and compare both in eval mode on a training batch
    print("comparing saved to original model response")
    model_saved, _ = load_model(model_path, Model, device=compute_device)
    if cfg.general.compile_model:
        model_saved.compile()
    model.eval()
    model_saved.eval()
    features = map_feature_keys(train_sampler.sample(cfg.training.batch_size)[2:], sampler_keys, device=compute_device)
    with torch.no_grad():
        logits = model(**features)
        logits_saved = model_saved(**features)
    assert torch.allclose(logits, logits_saved), "logits from the original and saved models do not match"
    rich.print("[green]success[/]")

    return model_path


def _setup_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(MODEL_TYPE, help=f"{MODEL_TYPE} training", description=__doc__)
    _add_arguments(parser)
    parser.set_defaults(func=_run)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = get_default_args(train_mlp)
    parser.add_argument(
        "--layout",
        type=str,
        choices=["default", "dense"],
        default=defaults.layout,
        help="type of connection layout in the MLP; default: %(default)s",
    )
    parser.add_argument(
        "--units",
        type=int,
        nargs="+",
        default=defaults.units,
        help="number of units of the hidden layers; default: %(default)s",
    )
    parser.add_argument(
        "--batch-norm",
        action=argparse.BooleanOptionalAction,
        default=defaults.batch_norm,
        help="apply batch normalization in hidden layers; default: %(default)s",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=defaults.learning_rate,
        help="learning rate of the optimizer; default: %(default)s",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=defaults.weight_decay,
        help="weight decay for the optimizer; default: %(default)s",
    )
    parser.add_argument(
        "--lbn-dim",
        type=int,
        default=defaults.lbn_dim,
        help="LBN dimension; not used when 0; default: %(default)s",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=defaults.dropout,
        help="dropout rate; default: %(default)s",
    )
    parser.add_argument(
        "--scheduler",
        default=defaults.scheduler_type,
        choices=["plateau", "plateau_cosine"],
        help="learning rate scheduler; default: %(default)s",
    )
    parser.add_argument(
        "--lr-warmup",
        type=int,
        default=defaults.lr_warmup,
        help="number of linear lr warmup steps; default: %(default)s",
    )
    parser.add_argument(
        "--lr-factor",
        type=float,
        default=defaults.lr_factor,
        help="factor to reduce the lr scale by on plateaus (plateau only); default: %(default)s",
    )
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=defaults.lr_patience,
        help="number of validations without improvement to detect a plateau; default: %(default)s",
    )
    parser.add_argument(
        "--t-max",
        type=int,
        default=defaults.t_max,
        help="number of cosine decay steps after the plateau (plateau_cosine only); default: %(default)s",
    )
    parser.add_argument(
        "--min-lr-scale",
        type=float,
        default=defaults.min_lr_scale,
        help="minimum lr scale, early stopping only starts counting once reached; default: %(default)s",
    )
    parser.add_argument(
        "--lr-decay-start",
        type=int,
        default=defaults.lr_decay_start,
        help="training step at which the cosine decay starts at the latest (at the first validation from then on), "
        "even without a plateau, disabled when negative (plateau_cosine only); default: %(default)s",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=defaults.ema_decay,
        help="decay of the exponential moving average of the weights used for validation and the checkpoint, "
        "disabled when 0; default: %(default)s",
    )
    parser.add_argument(
        "--amp",
        default=defaults.amp,
        choices=["none", "bf16", "fp16"],
        help="mixed precision mode of the autocast during training and validation; default: %(default)s",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=defaults.fold,
        choices=list(range(N_FOLDS)),
        help="the data fold to exclude from the training; default: %(default)s",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
        help="seed of the random generators; default: %(default)s",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=defaults.max_steps,
        help="maximum number of training steps, unlimited when not positive; default: %(default)s",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=defaults.compile_model,
        help="compile the full model (decorated methods of layers are always compiled); default: %(default)s",
    )
    parser.add_argument(
        "--checkpoint",
        dest="write_checkpoint",
        action=argparse.BooleanOptionalAction,
        default=defaults.write_checkpoint,
        help="write the checkpoint of the best model and test its reloading; default: %(default)s",
    )
    parser.add_argument(
        "--tensorboard",
        dest="write_tensorboard",
        action=argparse.BooleanOptionalAction,
        default=defaults.write_tensorboard,
        help="log to tensorboard; default: %(default)s",
    )
    parser.add_argument(
        "--no-write",
        "-n",
        action="store_true",
        help="shorthand for --no-checkpoint --no-tensorboard",
    )
    parser.add_argument(
        "--profile",
        "-p",
        action="store_true",
        help="enable training profiling",
    )
    parser.add_argument(
        "--timestamp",
        help="custom timestamp to end the run name with; default: the current date and time",
    )


def _run(args: argparse.Namespace) -> None:
    train_mlp(
        layout=args.layout,
        units=args.units,
        batch_norm=args.batch_norm,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        lbn_dim=args.lbn_dim,
        scheduler_type=args.scheduler,
        lr_warmup=args.lr_warmup,
        lr_factor=args.lr_factor,
        lr_patience=args.lr_patience,
        t_max=args.t_max,
        min_lr_scale=args.min_lr_scale,
        lr_decay_start=args.lr_decay_start,
        ema_decay=args.ema_decay,
        amp=args.amp,
        dropout=args.dropout,
        fold=args.fold,
        seed=args.seed,
        max_steps=args.max_steps,
        compile_model=args.compile,
        write_checkpoint=args.write_checkpoint and not args.no_write,
        write_tensorboard=args.write_tensorboard and not args.no_write,
        profile=args.profile,
        custom_timestamp=args.timestamp,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _add_arguments(parser)
    _run(parser.parse_args())

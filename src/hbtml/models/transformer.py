"""
Training of a multi-class event classifier with a transformer.
"""

from __future__ import annotations

__all__: list[str] = []

import argparse
import os

import rich
import torch
from torch.utils.tensorboard import SummaryWriter

from hbtml._types import Any, Callable, Collection
from hbtml.data import (
    TrainingClass,
    build_sampler,
    load_training_data,
)
from hbtml.features import PreprocessGlobal, PreprocessObjects, TrainingFeatures
from hbtml.layers import CategoricalEmbedding, DenseBlock, TransformerBlock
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
        global_embedding_values: list[list[int]],
        global_embedding_dim: int,
        global_mlp_dim: int | None,  # default: 1 x token_dim
        object_embedding_dim: int,
        obj_mlp_dim: int | None,  # default: 1 x token_dim
        token_dim: int,
        attention_dim: int,
        attention_mlp_dim: int | None,  # default: see TransformerBlock
        heads: int,
        blocks: int,
        use_pairs: bool,
        pair_mlp_dim: int | None,  # default: 0.5 x token_dim
        # use_consts: bool,
        # n_consts: int,
        # const_mlp_dim: int | None,  # default: 0.5 x token_dim
        # const_token_dim: int,
        # const_attention_dim: int,
        # const_attention_mlp_dim: int | None,  # default: see TransformerBlock
        # const_heads: int,
        # const_blocks: int,
        rms_norm: bool,
        dropout: float,
        attention_dropout: float,
        output_dim: int,
        out_mlp_dim: int | None,  # default: 1 x token_dim
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()

        # store configuration
        # self.use_consts = use_consts
        self.use_pairs = use_pairs

        # class token
        self.class_token = torch.nn.Parameter(torch.zeros(1, 1, token_dim))
        torch.nn.init.normal_(self.class_token, std=0.02, generator=generator)

        # global token layers
        self.preprocess_global = PreprocessGlobal()
        global_embedding_values = global_embedding_values + self.preprocess_global.embedding_values
        n_in_global = self.preprocess_global.n_out + global_embedding_dim
        self.global_embedding = CategoricalEmbedding(global_embedding_values, global_embedding_dim, generator=generator)
        global_mlp_dim = global_mlp_dim or token_dim
        self.global_mlp = torch.nn.ModuleList([
            DenseBlock(n_in_global, global_mlp_dim, "gelu", generator=generator),
            DenseBlock(global_mlp_dim, token_dim, "linear", generator=generator),
        ])

        # object token layers
        self.preprocess_objs = PreprocessObjects(use_pairs=use_pairs)
        obj_embedding_values = self.preprocess_objs.embedding_values
        n_in_obj = self.preprocess_objs.n_out[-1] + object_embedding_dim
        self.obj_embedding = CategoricalEmbedding(obj_embedding_values, object_embedding_dim, generator=generator)
        obj_mlp_dim = obj_mlp_dim or (token_dim // 2)
        self.obj_mlp = torch.nn.ModuleList([
            DenseBlock(n_in_obj, obj_mlp_dim, "gelu", generator=generator),
            DenseBlock(obj_mlp_dim, token_dim, "linear", generator=generator),
        ])

        # pair bias layers
        if self.use_pairs:
            n_in_pair = self.preprocess_objs.n_out_pairs[-1]
            assert n_in_pair > 0
            pair_mlp_dim = pair_mlp_dim or (token_dim // 2)
            self.pair_mlp = torch.nn.ModuleList([
                DenseBlock(n_in_pair, pair_mlp_dim, "gelu", generator=generator),
                DenseBlock(pair_mlp_dim, pair_mlp_dim, "gelu", generator=generator),
                DenseBlock(pair_mlp_dim, heads, "linear", zero_init=True, generator=generator),
            ])

        # constituent token layers
        # if self.use_consts:
        #     assert n_consts > 0, "number of constituents must be positive"
        #     self.preprocess_consts = PreprocessConstituents(n_consts)
        #     const_mlp_dim = const_mlp_dim or (token_dim // 2)
        #     self.const_mlp = torch.nn.ModuleList([
        #         DenseBlock(self.preprocess_consts.n_out[-1], const_mlp_dim, "gelu", generator=generator),
        #         DenseBlock(const_mlp_dim, const_token_dim, "linear", generator=generator),
        #     ])
        #     self.const_transformer_blocks = torch.nn.ModuleList([
        #         TransformerBlock(
        #             token_dim=const_token_dim,
        #             query_dim=0,
        #             attention_dim=const_attention_dim,
        #             heads=const_heads,
        #             mlp_dim=const_attention_mlp_dim,
        #             rms_norm=rms_norm,
        #             dropout=dropout,
        #             attention_dropout=attention_dropout,
        #             generator=generator,
        #         )
        #         for _ in range(const_blocks)
        #     ])
        #     self.const_transformer_cross_pool = TransformerBlock(
        #         token_dim=const_token_dim,
        #         query_dim=token_dim,
        #         attention_dim=const_attention_dim,
        #         heads=const_heads,
        #         mlp_dim=const_attention_mlp_dim,
        #         rms_norm=rms_norm,
        #         dropout=dropout,
        #         attention_dropout=attention_dropout,
        #         generator=generator,
        #     )

        # transformer blocks
        self.transformer_blocks = torch.nn.ModuleList([
            TransformerBlock(
                token_dim=token_dim,
                query_dim=0,
                attention_dim=attention_dim,
                heads=heads,
                mlp_dim=attention_mlp_dim,
                rms_norm=rms_norm,
                dropout=dropout,
                attention_dropout=attention_dropout,
                generator=generator,
            )
            for _ in range(blocks)
        ])

        # class extraction layers
        out_mlp_dim = out_mlp_dim or token_dim
        self.out_blocks = torch.nn.ModuleList([
            getattr(torch.nn, "RMSNorm" if rms_norm else "LayerNorm")(token_dim),
            DenseBlock(token_dim, out_mlp_dim, "gelu", generator=generator),
            DenseBlock(out_mlp_dim, output_dim, "linear", zero_init=True, generator=generator),
        ])
        torch.nn.init.normal_(self.out_blocks[-1].linear.weight, std=1e-3, generator=generator)  # type: ignore[union-attr,arg-type]

    @property
    def n_out(self) -> int:
        return self.out_blocks[-1].n_out  # type: ignore[return-value]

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
        log("measure object standardization parameters ...")
        self.preprocess_objs.standardize(training_classes, sampler, device=device, generator=generator)
        # if self.use_consts:
        #     log("measure constituent standardization parameters ...")
        #     self.preprocess_consts.standardize(training_classes, sampler, device=device, generator=generator)
        log("standardization done")

    def forward(
        self,
        *,
        objects: torch.Tensor,
        global_cat: torch.Tensor,
        # constituents: torch.Tensor | None = None,
        headless: bool = False,
    ) -> torch.Tensor:
        # B  -> batch
        # O  -> object dim
        # T  -> number of tokens (O + global + class = O + 2)
        # D  -> token dim
        # Dc -> token dim, constituent transformer
        # H  -> number of heads
        # C  -> constituent dim
        # P  -> number of objects that get assigned constituents
        # actual numbers might be examples
        B = objects.shape[0]

        #
        # global token
        #

        # preprocess
        global_cont, global_obj_cat = self.preprocess_global(objects)  # (B,22), (B,2)

        # categorical embedding, optionally including objects
        if global_obj_cat is not None:
            global_cat = torch.cat([global_cat, global_obj_cat], dim=-1)
        global_cat = self.global_embedding(global_cat)

        # combine and create token
        global_token = torch.cat([global_cont, global_cat], dim=-1)
        for block in self.global_mlp:
            global_token = block(global_token)  # (B, D)

        #
        # object token
        #

        # preprocess
        obj_cont, obj_mask, obj_cat, pairs_cont = self.preprocess_objs(objects)  # (B,O,7), (B,O), (B,O,1), (B,O,O,5)

        # categorical embedding
        obj_cat = self.obj_embedding(obj_cat)

        # combine and create object token
        obj_tokens = torch.cat([obj_cont, obj_cat], dim=-1)
        for block in self.obj_mlp:
            obj_tokens = block(obj_tokens)  # (B,O,D)

        #
        # attention bias from pairs
        #

        pair_bias = None
        if self.use_pairs:
            assert pairs_cont is not None

            # layers
            pair_bias = pairs_cont
            for block in self.pair_mlp:
                pair_bias = block(pair_bias)  # (B,O,O,H)

            # permute to achieve (B,H,O,O)
            pair_bias = pair_bias.permute(0, 3, 1, 2)

            # then zero pad at the front to accomodate class and global token into (B,H,T,T)
            pair_bias = torch.nn.functional.pad(pair_bias, (2, 0, 2, 0))

        #
        # constituent tokens
        #

        # if self.use_consts:
        #     assert constituents is not None

        #     # preprocess
        #     const_cont, const_mask, _ = self.preprocess_consts(objects, constituents)  # (B,P,C,6), (B,P,C)

        #     # parents with at least one constituent
        #     P = const_mask.shape[1]
        #     has_consts = const_mask.any(dim=-1)  # (B,P)

        #     # layers
        #     const_tokens = const_cont
        #     for block in self.const_mlp:
        #         const_tokens = block(const_tokens)  # (B,P,C,Dc)

        #     # key mask, unmasking slot 0 of parents without constituents to avoid rows with only -inf values
        #     # (their output is gated below)
        #     key_mask = const_mask.clone()
        #     key_mask[..., 0] |= ~has_consts
        #     key_mask = key_mask[:, :, None, None, :]  # (B,P,1,1,C)

        #     # self-attention blocks
        #     for block in self.const_transformer_blocks:
        #         const_tokens = block(const_tokens, mask=key_mask)  # (B,P,C,Dc)

        #     # cross-attention pooling
        #     pooled = self.const_transformer_cross_pool(
        #         const_tokens,
        #         q=obj_tokens[:, :P, None],
        #         mask=key_mask,
        #     ).squeeze(2)  # (B,P,1,D)>(B,P,D)

        #     # keep parents without constituents unchanged
        #     pooled = torch.where(has_consts[..., None], pooled, obj_tokens[:, :P])
        #     obj_tokens = torch.cat([pooled, obj_tokens[:, P:]], dim=1)  # (B,O,D)

        #
        # combine tokens
        #

        tokens = torch.cat([
            self.class_token.expand(B, -1, -1),
            global_token[:, None, :],
            obj_tokens,
        ], dim=1)

        #
        # transformer blocks
        #

        attn_mask = torch.nn.functional.pad(obj_mask[:, None, None], (2, 0), value=True)  # (B,1,1,T)
        for block in self.transformer_blocks:
            tokens = block(tokens, bias=pair_bias, mask=attn_mask)

        #
        # pass class token through outputs
        #

        y = tokens[:, 0]
        for block in self.out_blocks:
            y = block(y)

        return y


def train_transformer(
    use_pairs: bool = True,
    token_dim: int = 128,
    blocks: int = 8,
    learning_rate: float = 3e-3,
    weight_decay: float = 0.3,
    scheduler_type: str = "plateau_cosine",
    lr_warmup: int = 1500,
    lr_factor: float = 0.2,
    lr_patience: int = 3,
    t_max: int = 2500,
    min_lr_scale: float = 1e-3,
    lr_decay_start: int = 20_000,
    ema_decay: float = 0.999,
    amp: str = "bf16",
    dropout: float = 0.1,
    attention_dim_factor: float = 1.0,
    attention_dropout: float = 0.1,
    rms_norm: bool = False,
    fold: int = 0,
    seed: int = 1,
    max_steps: int = -1,
    compile_model: bool = True,
    write_checkpoint: bool = True,
    write_tensorboard: bool = True,
    profile: bool = False,
    custom_timestamp: str | None = None,
) -> str | None:
    # training config
    cfg: DotDict[str, DotDict[str, Any]] = DotDict.wrap({
        "general": {
            "seed": seed,
            "compile_model": compile_model,
        },
        "data": {
            "max_files": None,
            # "n_consts": 0,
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
                },
            },
            "dy": {
                "label": 2,
                "sampler_weight": 1,
                "processes": {
                    "dy_ee_1j": {"weight": 1.0},
                    "dy_ee_2j": {"weight": 1.0},
                    "dy_mumu_1j": {"weight": 1.0},
                    "dy_mumu_2j": {"weight": 1.0},
                    "dy_tautau_1j": {"weight": 1.0},
                    "dy_tautau_2j": {"weight": 1.0},
                },
            },
        },
        "model": {
            "global_embedding_dim": 8,
            "global_mlp_dim": token_dim,
            "object_embedding_dim": 8,
            "obj_mlp_dim": token_dim,
            "token_dim": token_dim,
            "attention_dim": int(token_dim * attention_dim_factor),
            "attention_mlp_dim": None,  # defaults to stream dim (token_dim)
            "heads": 8,
            "blocks": blocks,
            "use_pairs": use_pairs,
            "pair_mlp_dim": token_dim // 2,
            # "use_consts": n_consts > 0,
            # "n_consts": n_consts,
            # "const_mlp_dim": const_token_dim,
            # "const_token_dim": const_token_dim,
            # "const_attention_dim": int(const_token_dim * const_attention_dim_factor),
            # "const_attention_mlp_dim": None,  # defaults to stream dim (token dim for SA, query dim for CA)
            # "const_heads": 4,
            # "const_blocks": const_blocks,
            "rms_norm": rms_norm,
            "dropout": dropout,
            "attention_dropout": attention_dropout,
            "out_mlp_dim": token_dim,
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

    # consistency check and overwrites
    # if cfg.data.n_consts < 1:
    #     cfg.data.n_consts = 0
    #     cfg.model.use_consts = False
    # if not cfg.model.use_consts or cfg.model.n_consts < 1:
    #     cfg.model.use_consts = False
    #     cfg.model.n_consts = 0
    #     cfg.model.const_blocks = 0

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
            ("TD", cfg.model.token_dim),
            ("TH", cfg.model.heads),
            ("TB", cfg.model.blocks),
            ("PB", cfg.model.use_pairs),
            ("RM", cfg.model.rms_norm),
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
        global_embedding_values=training_features.meta().get("global_cat_values", []),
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
        sampler_keys=list(next(iter(next(iter(training_classes.values())).train_data.values())).inputs.keys()),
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
    defaults = get_default_args(train_transformer)
    parser.add_argument(
        "--pairs",
        dest="use_pairs",
        action=argparse.BooleanOptionalAction,
        default=defaults.use_pairs,
        help="use pair-wise object biases; default: %(default)s",
    )
    parser.add_argument(
        "--token-dim",
        type=int,
        default=defaults.token_dim,
        help="dimension of tokens in the main transformer; default: %(default)s",
    )
    parser.add_argument(
        "--blocks",
        type=int,
        default=defaults.blocks,
        help="number of blocks in the main transformer; default: %(default)s",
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
        "--dropout",
        type=float,
        default=defaults.dropout,
        help="dropout rate; default: %(default)s",
    )
    parser.add_argument(
        "--attention-dim-factor",
        type=float,
        default=defaults.attention_dim_factor,
        help="factor to scale the attention dimension by relative to the token dim; default: %(default)s",
    )
    parser.add_argument(
        "--attention-dropout",
        type=float,
        default=defaults.attention_dropout,
        help="dropout rate in transformer attention blocks; default: %(default)s",
    )
    parser.add_argument(
        "--rms-norm",
        action=argparse.BooleanOptionalAction,
        default=defaults.rms_norm,
        help="use RMSNorm instead of LayerNorm; default: %(default)s",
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
    train_transformer(
        use_pairs=args.use_pairs,
        token_dim=args.token_dim,
        blocks=args.blocks,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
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
        attention_dim_factor=args.attention_dim_factor,
        attention_dropout=args.attention_dropout,
        rms_norm=args.rms_norm,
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

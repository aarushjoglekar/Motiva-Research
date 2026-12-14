MODE = "demo"  # "train", "test", or "demo"

SONG = "TwinkleTwinkleRousseau"

RUN_DIR = None

MAX_STEPS = 5_000_000
EVAL_EPISODES = 1
RECORD_VIDEO = True
DEMO_BACKEND = "video"  # "video" or "viewer"
CONSTANT_VELOCITY_SOUND = False
VELOCITY_REWARD = True
VELOCITY_CONTROL = True

import json
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "robopianist-rl"))

import dm_env_wrappers as wrappers
import replay
import sac
import specs
from flax import serialization

import robopianist.wrappers as robopianist_wrappers
from robopianist import suite
from robopianist.models.piano import piano_constants

import dynamics_eval

# for compatibility on nvidia dgx spark
import dm_env_wrappers._src.single_precision as _single_precision
import tree as _tree


def _convert_value(nested_value):
    def _convert(value):
        if value is not None:
            value = np.asarray(value)
            if np.issubdtype(value.dtype, np.float64):
                value = value.astype(np.float32)
            elif np.issubdtype(value.dtype, np.int64):
                value = value.astype(np.int32)
        return value

    return _tree.map_structure(_convert, nested_value)


_single_precision._convert_value = _convert_value

CONFIG_FILE = "config.json"
CHECKPOINT_FILE = "checkpoint.msgpack"
EVAL_FILE = "eval.json"
EVAL_HISTORY_FILE = "eval_history.jsonl"
WINDOW_FRACTION = 0.1


@dataclass(frozen=True)
class EnvConfig:
    """Task settings. Saved at train time and reloaded for test/demo."""

    n_steps_lookahead: int = 10
    trim_silence: bool = True
    gravity_compensation: bool = True
    reduced_action_space: bool = True
    control_timestep: float = 0.05
    stretch_factor: float = 1.0
    shift_factor: int = 0
    wrong_press_termination: bool = False
    disable_fingering_reward: bool = False
    disable_forearm_reward: bool = False
    disable_colorization: bool = False
    disable_hand_collisions: bool = False
    primitive_fingertip_collisions: bool = True
    frame_stack: int = 1
    clip: bool = True
    action_reward_observation: bool = True
    velocity_reward: bool = False
    velocity_control: bool = False
    enable_velocity_goal: bool = False


@dataclass(frozen=True)
class Args:
    mode: str = "train"
    song: str = "TwinkleTwinkleRousseau"
    run_dir: Optional[Path] = None
    seed: int = 42

    # Training.
    max_steps: int = 5_000_000
    warmstart_steps: int = 5_000
    log_interval: int = 1_000
    eval_interval: int = 10_000
    """Run a quick eval and save a checkpoint every this many steps."""
    batch_size: int = 256
    discount: float = 0.8
    replay_capacity: int = 1_000_000
    tqdm_bar: bool = True
    wandb_mode: str = "disabled"
    """'online' to log to Weights & Biases, 'disabled' to skip."""
    wandb_project: str = "robopianist"

    # Test / demo.
    eval_episodes: int = 1
    record_video: bool = True
    demo_backend: str = "viewer"
    constant_velocity_sound: bool = False
    record_resolution: Tuple[int, int] = (480, 640)
    camera_id: Optional[str] = "piano/back"

    env: EnvConfig = EnvConfig()
    agent_config: sac.SACConfig = sac.SACConfig(
        critic_dropout_rate=0.01,
        critic_layer_norm=True,
        hidden_dims=(256, 256, 256),
    )


def resolve_environment_name(song: str) -> str:
    if song in suite.ALL:
        return song
    matches = [name for name in suite.ALL if name.split("-")[-2] == song]
    if not matches:
        matches = [name for name in suite.ALL if song.lower() in name.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(
            f"Unknown song '{song}'. Examples: {', '.join(suite.DEBUG + suite.ETUDE_12[:3])}"
        )
    raise ValueError(f"Song '{song}' is ambiguous, pick one of: {matches}")


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, _ = divmod(rem, 60)
    return (
        f"{days}d {hours:02d}h{minutes:02d}m" if days else f"{hours:02d}h{minutes:02d}m"
    )


VELOCITY_MAPPING_NAMES = (
    "QVEL_TO_MIDI_LO",
    "QVEL_TO_MIDI_HI",
    "MIN_MIDI_VELOCITY",
    "MAX_MIDI_VELOCITY",
)


def song_dir_name(environment_name: str) -> str:
    return environment_name.split("-")[-2]


def variant_dir_name(cfg: EnvConfig) -> str:
    control = "velocity_control" if cfg.velocity_control else "position_control"
    reward = "velocity_reward" if cfg.velocity_reward else "no_velocity_reward"
    return f"{control}-{reward}"


def default_run_dir(environment_name: str, cfg: EnvConfig) -> Path:
    return (
        Path(__file__).resolve().parent
        / "runs"
        / song_dir_name(environment_name)
        / variant_dir_name(cfg)
    )


def get_env(
    environment_name: str,
    cfg: EnvConfig,
    seed: int,
    record_dir: Optional[Path] = None,
    record_resolution: Tuple[int, int] = (480, 640),
    camera_id: Optional[str] = "piano/back",
    musical_metrics: bool = True,
):
    env = suite.load(
        environment_name=environment_name,
        seed=seed,
        stretch=cfg.stretch_factor,
        shift=cfg.shift_factor,
        task_kwargs=dict(
            n_steps_lookahead=cfg.n_steps_lookahead,
            trim_silence=cfg.trim_silence,
            gravity_compensation=cfg.gravity_compensation,
            reduced_action_space=cfg.reduced_action_space,
            control_timestep=cfg.control_timestep,
            wrong_press_termination=cfg.wrong_press_termination,
            disable_fingering_reward=cfg.disable_fingering_reward,
            disable_forearm_reward=cfg.disable_forearm_reward,
            disable_colorization=cfg.disable_colorization,
            disable_hand_collisions=cfg.disable_hand_collisions,
            primitive_fingertip_collisions=cfg.primitive_fingertip_collisions,
            change_color_on_activation=True,
            velocity_reward=cfg.velocity_reward,
            enable_velocity_goal=cfg.enable_velocity_goal,
            velocity_control=cfg.velocity_control,
        ),
    )
    if record_dir is not None:
        env = robopianist_wrappers.PianoSoundVideoWrapper(
            environment=env,
            record_dir=record_dir,
            record_every=1,
            camera_id=camera_id,
            height=record_resolution[0],
            width=record_resolution[1],
        )
    env = wrappers.EpisodeStatisticsWrapper(environment=env, deque_size=1)
    if musical_metrics:
        env = robopianist_wrappers.MidiEvaluationWrapper(environment=env, deque_size=1)
    if cfg.action_reward_observation:
        env = wrappers.ObservationActionRewardWrapper(env)
    env = wrappers.ConcatObservationWrapper(env)
    if cfg.frame_stack > 1:
        env = wrappers.FrameStackingWrapper(
            env, num_frames=cfg.frame_stack, flatten=True
        )
    env = wrappers.CanonicalSpecWrapper(env, clip=cfg.clip)
    env = wrappers.SinglePrecisionWrapper(env)
    env = wrappers.DmControlWrapper(env)
    return env


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, np.ndarray):
        return _to_jsonable(x.tolist())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _nan_if_none(x) -> float:
    return float("nan") if x is None else float(x)


def _from_dict(cls, d: Dict[str, Any]):
    kwargs = {}
    for f in fields(cls):
        if f.name in d:
            v = d[f.name]
            kwargs[f.name] = tuple(v) if isinstance(v, list) else v
    return cls(**kwargs)


def save_config(run_dir: Path, environment_name: str, args: Args) -> None:
    config = {
        "environment_name": environment_name,
        "seed": args.seed,
        "discount": args.discount,
        "env": asdict(args.env),
        "agent_config": asdict(args.agent_config),
        "velocity_mapping": velocity_mapping(),
    }
    (run_dir / CONFIG_FILE).write_text(json.dumps(_to_jsonable(config), indent=2))


def load_config(run_dir: Path) -> Dict[str, Any]:
    path = run_dir / CONFIG_FILE
    if not path.exists():
        raise FileNotFoundError(
            f'No {CONFIG_FILE} in {run_dir}; train first (MODE = "train").'
        )
    config = json.loads(path.read_text())
    config["env"] = _from_dict(EnvConfig, _upgrade_env_config(config["env"]))
    config["agent_config"] = _from_dict(sac.SACConfig, config["agent_config"])
    check_velocity_mapping(config)
    return config


def _upgrade_env_config(env: Dict[str, Any]) -> Dict[str, Any]:
    env = dict(env)
    coef = env.pop("velocity_reward_coef", None)
    mode = env.pop("velocity_reward_mode", "first_strike")
    if coef is not None and "velocity_reward" not in env:
        if coef and (coef != 1.5 or mode != "first_strike"):
            raise ValueError(
                f"This run was trained with velocity reward coef {coef} / mode {mode!r}; "
                "only coef 1.5 with first-strike credit is supported now."
            )
        env["velocity_reward"] = bool(coef)
    # Velocity control used to have switches for 2x finger/wrist speeds and for the
    # knuckle/wrist Kp; both are now built into the hand's tables, so only runs
    # trained with both on can be loaded.
    double = env.pop("double_velocity_speed", False)
    kp = env.pop("velocity_kp", False)
    if env.get("velocity_control") and not (double and kp):
        raise ValueError(
            "This run was trained with velocity control without the 2x finger/wrist "
            "speeds or the knuckle/wrist Kp; only runs with both are supported now."
        )
    return env


def velocity_mapping() -> Dict[str, float]:
    return {name: getattr(piano_constants, name) for name in VELOCITY_MAPPING_NAMES}


def check_velocity_mapping(config: Dict[str, Any]) -> None:
    saved = config.get("velocity_mapping")
    if saved is None:
        return
    current = velocity_mapping()
    diff = {
        k: (saved[k], current[k])
        for k in saved
        if k in current and saved[k] != current[k]
    }
    if not diff:
        return
    detail = ", ".join(f"{k}: trained {a}, now {b}" for k, (a, b) in diff.items())
    if config["env"].velocity_reward:
        raise ValueError(
            f"Velocity mapping differs from training ({detail}). The policy was trained "
            "on rewards from the saved mapping; unset the QVEL_TO_MIDI_*/*_MIDI_VELOCITY environment variables."
        )
    print(
        f"Warning: velocity mapping differs from training ({detail}); "
        "dynamics metrics will not match the training-time scale."
    )


def save_checkpoint(run_dir: Path, agent: sac.SAC, step: int) -> None:
    tmp = run_dir / (CHECKPOINT_FILE + ".tmp")
    tmp.write_bytes(serialization.to_bytes(agent))
    tmp.replace(run_dir / CHECKPOINT_FILE)
    (run_dir / "checkpoint_step.txt").write_text(f"{step}\n")


def load_agent(run_dir: Path, env, config: Dict[str, Any]) -> sac.SAC:
    path = run_dir / CHECKPOINT_FILE
    if not path.exists():
        raise FileNotFoundError(
            f'No {CHECKPOINT_FILE} in {run_dir}; train first (MODE = "train").'
        )
    template = sac.SAC.initialize(
        spec=specs.EnvironmentSpec.make(env),
        config=config["agent_config"],
        seed=config["seed"],
        discount=config["discount"],
    )
    return serialization.from_bytes(template, path.read_bytes())


def run_episode(
    env, agent: sac.SAC, tracker: Optional[dynamics_eval.DynamicsTracker] = None
) -> Dict[str, float]:
    timestep = env.reset()
    if tracker is not None:
        tracker.reset()
    while not timestep.last():
        timestep = env.step(agent.eval_actions(timestep.observation))
        if tracker is not None:
            tracker.record_step()
    stats = {f"episode_{k}": float(v) for k, v in env.get_statistics().items()}
    music = {k: float(v) for k, v in env.get_musical_metrics().items()}
    return {**music, **stats}


def train(args: Args, environment_name: str, run_dir: Path) -> None:
    import wandb
    from tqdm import tqdm

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / EVAL_HISTORY_FILE).unlink(missing_ok=True)
    save_config(run_dir, environment_name, args)

    random.seed(args.seed)
    np.random.seed(args.seed)

    wandb.init(
        project=args.wandb_project,
        config=_to_jsonable(asdict(args)),
        mode=args.wandb_mode,
        name=f"SAC-{song_dir_name(environment_name)}-{args.seed}",
        dir=str(run_dir),
    )

    env = get_env(environment_name, args.env, args.seed, musical_metrics=False)
    eval_env = get_env(environment_name, args.env, args.seed)
    eval_tracker = dynamics_eval.DynamicsTracker(
        eval_env.task, song=song_dir_name(environment_name)
    )
    if args.env.velocity_reward:
        print("Velocity reward on (weight 1.5, first strikes).")
    spec = specs.EnvironmentSpec.make(env)

    agent = sac.SAC.initialize(
        spec=spec, config=args.agent_config, seed=args.seed, discount=args.discount
    )
    replay_buffer = replay.Buffer(
        state_dim=spec.observation_dim,
        action_dim=spec.action_dim,
        max_size=args.replay_capacity,
        batch_size=args.batch_size,
    )

    control = "velocity" if args.env.velocity_control else "position"
    print(f"Training on {environment_name} ({control} control) -> {run_dir}")
    timestep = env.reset()
    replay_buffer.insert(timestep, None)
    start_time = time.time()
    window_time, window_step = start_time, 0
    best_f1 = -1.0

    for i in tqdm(range(1, args.max_steps + 1), disable=not args.tqdm_bar):
        if i < args.warmstart_steps:
            action = spec.sample_action(random_state=env.random_state)
        else:
            agent, action = agent.sample_actions(timestep.observation)

        timestep = env.step(action)
        replay_buffer.insert(timestep, action)

        if timestep.last():
            wandb.log(
                {f"train/{k}": v for k, v in env.get_statistics().items()}, step=i
            )
            timestep = env.reset()
            replay_buffer.insert(timestep, None)

        if i >= args.warmstart_steps and replay_buffer.is_ready():
            agent, metrics = agent.update(replay_buffer.sample())
            if i % args.log_interval == 0:
                wandb.log({f"train/{k}": float(v) for k, v in metrics.items()}, step=i)

        if i % args.log_interval == 0:
            wandb.log({"train/fps": int(i / (time.time() - start_time))}, step=i)

        if i % args.eval_interval == 0:
            result = run_episode(eval_env, agent, eval_tracker)
            dyn = eval_tracker.finish().metrics
            result["velocity_mae"] = _nan_if_none(dyn["velocity_mae"])
            wandb.log({f"eval/{k}": v for k, v in result.items()}, step=i)
            save_checkpoint(run_dir, agent, i)
            with open(run_dir / EVAL_HISTORY_FILE, "a") as f:
                f.write(json.dumps(_to_jsonable({"step": i, **result})) + "\n")
            now = time.time()
            steps_per_sec = (i - window_step) / max(now - window_time, 1e-6)
            eta = (args.max_steps - i) / max(steps_per_sec, 1e-6)
            window_time, window_step = time.time(), i
            msg = (
                f"[step {i:,}/{args.max_steps:,} | elapsed {format_duration(now - start_time)}"
                f" | {steps_per_sec:.0f} steps/s | ETA {format_duration(eta)}] eval f1={result['f1']:.3f} "
                f"precision={result['precision']:.3f} recall={result['recall']:.3f} "
                f"return={result['episode_return']:.1f} vel_mae={result['velocity_mae']:.1f}"
            )
            if result["f1"] > best_f1:
                best_f1 = result["f1"]
                (run_dir / "best").mkdir(exist_ok=True)
                save_checkpoint(run_dir / "best", agent, i)
                (run_dir / "best" / CONFIG_FILE).write_text(
                    (run_dir / CONFIG_FILE).read_text()
                )
                msg += " (new best)"
            tqdm.write(msg)

    save_checkpoint(run_dir, agent, args.max_steps)
    wandb.finish()
    print(f"Done. Checkpoint saved to {run_dir / CHECKPOINT_FILE}")


def windowed_metrics(run_dir: Path) -> Optional[Dict[str, Any]]:
    path = run_dir / EVAL_HISTORY_FILE
    if not path.exists():
        return None
    history = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    if not history:
        return None
    last_step = max(h["step"] for h in history)
    start = last_step * (1 - WINDOW_FRACTION)
    window = [h for h in history if h["step"] > start] or history[-1:]
    keys = [
        "precision",
        "recall",
        "f1",
        "sustain_precision",
        "sustain_recall",
        "sustain_f1",
        "velocity_mae",
    ]
    out: Dict[str, Any] = {}
    for k in keys:
        vals = [h[k] for h in window if h.get(k) is not None and np.isfinite(h[k])]
        if vals:
            out[k] = float(np.mean(vals))
    out.update(
        window_steps=[window[0]["step"], window[-1]["step"]],
        num_evals=len(window),
        window_fraction=WINDOW_FRACTION,
    )
    return out


def test(args: Args, run_dir: Path) -> None:
    config = load_config(run_dir)
    environment_name = config["environment_name"]
    song = song_dir_name(environment_name)
    video_dir = (
        run_dir / "videos" / video_subdir("test", args) if args.record_video else None
    )
    env = get_env(
        environment_name,
        config["env"],
        args.seed,
        record_dir=video_dir,
        record_resolution=args.record_resolution,
        camera_id=args.camera_id,
    )
    agent = load_agent(run_dir, env, config)
    tracker = dynamics_eval.DynamicsTracker(env.task, song=song)

    episodes = []
    dynamics_results = []
    videos = []
    for ep in range(args.eval_episodes):
        result = run_episode(env, agent, tracker)
        dyn = tracker.finish()
        dynamics_results.append(dyn)
        episodes.append(result)
        if video_dir is not None:
            videos.append(str(env.latest_filename))
        print(
            f"episode {ep}: f1={result['f1']:.3f} precision={result['precision']:.3f} "
            f"recall={result['recall']:.3f} return={result['episode_return']:.1f} | "
            f"velocity MAE={dynamics_eval._fmt(dyn.metrics['velocity_mae'])} "
            f"restrikes={dyn.metrics['restrikes']} strays={dyn.metrics['strays']}"
        )

    keys = episodes[0].keys()
    mean = {k: float(np.mean([e[k] for e in episodes])) for k in keys}
    std = {k: float(np.std([e[k] for e in episodes])) for k in keys}
    step_file = run_dir / "checkpoint_step.txt"

    windowed = windowed_metrics(run_dir)
    plots = dynamics_eval.save_plots(
        dynamics_results[0],
        run_dir,
        title=song,
        windowed_mae=(windowed or {}).get("velocity_mae"),
    )

    report = {
        "environment_name": environment_name,
        "checkpoint": str(run_dir / CHECKPOINT_FILE),
        "checkpoint_step": int(step_file.read_text()) if step_file.exists() else None,
        "num_episodes": args.eval_episodes,
        "seed": args.seed,
        "metrics": mean,
        "metrics_std": std,
        "windowed": windowed,
        "dynamics": dynamics_eval.aggregate([d.metrics for d in dynamics_results]),
        "episodes": [
            {**e, "dynamics": d.metrics, "notes": d.notes, "events": d.events}
            for e, d in zip(episodes, dynamics_results)
        ],
        "plots": [str(p) for p in plots],
        "videos": videos,
        "sound": (
            "constant velocity 127"
            if args.constant_velocity_sound
            else "strike velocity"
        ),
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out = run_dir / EVAL_FILE
    out.write_text(json.dumps(_to_jsonable(report), indent=2))
    headline = [
        "velocity_mae",
        "velocity_rmse",
        "velocity_bias",
        "first",
        "restrikes",
        "strays",
        "frame_recall",
    ]
    windowed_headline = {
        f"windowed_{k}": v
        for k, v in (windowed or {}).items()
        if k in ("f1", "velocity_mae")
    }
    print(
        json.dumps(
            _to_jsonable(
                {
                    **mean,
                    **{k: report["dynamics"][k] for k in headline},
                    **windowed_headline,
                }
            ),
            indent=2,
        )
    )
    print(f"Wrote {out}" + (f" and {len(plots)} plots" if plots else ""))


def demo(args: Args, run_dir: Path) -> None:
    config = load_config(run_dir)
    environment_name = config["environment_name"]

    if args.demo_backend not in ("video", "viewer"):
        raise ValueError(f"Unknown demo backend {args.demo_backend!r}; use 'video' or 'viewer'")

    if args.demo_backend == "video":
        video_dir = run_dir / "videos" / video_subdir("demo", args)
        env = get_env(
            environment_name,
            config["env"],
            args.seed,
            record_dir=video_dir,
            record_resolution=args.record_resolution,
            camera_id=args.camera_id,
        )
        agent = load_agent(run_dir, env, config)
        result = run_episode(env, agent)
        video = env.latest_filename
        print(f"f1={result['f1']:.3f}  video: {video}")
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.run([opener, str(video)], check=False)
        return

    from robopianist import viewer

    env = get_env(environment_name, config["env"], args.seed)
    agent = load_agent(run_dir, env, config)

    def policy(timestep):
        return agent.eval_actions(timestep.observation)

    viewer.launch(lambda: env, policy=policy, title=f"RoboPianist - {environment_name}")


def video_subdir(mode: str, args: Args) -> str:
    return f"{mode}_constant_velocity" if args.constant_velocity_sound else mode


def set_constant_velocity_sound() -> None:
    """Every NoteOn sent to the synthesizer gets velocity 127 (sound-only mapping;
    `onset_velocity`, and so the metrics and any reward, are unaffected)."""
    piano_constants.AUDIO_MIN_MIDI_VELOCITY = 127
    piano_constants.AUDIO_MAX_MIDI_VELOCITY = 127


def main(args: Args) -> None:
    if args.mode != "train" and args.constant_velocity_sound:
        set_constant_velocity_sound()
    if args.run_dir is not None:
        run_dir = args.run_dir
        if args.mode != "train" and (run_dir / CONFIG_FILE).exists():
            environment_name = json.loads((run_dir / CONFIG_FILE).read_text())[
                "environment_name"
            ]
        else:
            environment_name = resolve_environment_name(args.song)
    else:
        environment_name = resolve_environment_name(args.song)
        run_dir = default_run_dir(environment_name, args.env)
    print(f"Run folder: {run_dir}")

    if args.mode == "train":
        train(args, environment_name, run_dir)
    elif args.mode == "test":
        test(args, run_dir)
    elif args.mode == "demo":
        demo(args, run_dir)
    else:
        raise ValueError(f"Unknown mode {args.mode!r}; use 'train', 'test', or 'demo'")


if __name__ == "__main__":
    main(
        Args(
            mode=MODE,
            song=SONG,
            run_dir=Path(RUN_DIR) if RUN_DIR is not None else None,
            max_steps=MAX_STEPS,
            eval_episodes=EVAL_EPISODES,
            record_video=RECORD_VIDEO,
            demo_backend=DEMO_BACKEND,
            constant_velocity_sound=CONSTANT_VELOCITY_SOUND,
            env=EnvConfig(
                velocity_reward=VELOCITY_REWARD,
                velocity_control=VELOCITY_CONTROL,
            ),
        )
    )

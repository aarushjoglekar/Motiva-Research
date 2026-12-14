from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from robopianist.models.piano import piano_constants

NUM_KEYS = piano_constants.NUM_KEYS

LOUD_SOFT_SPLITS: Dict[str, Tuple[float, float]] = {
    "TwinkleTwinkleRousseau": (40.0, 45.0),
}

TARGET_BAND_WIDTH = 16

def _mean(x) -> Optional[float]:
    return float(np.mean(x)) if len(x) else None


def _std(x) -> Optional[float]:
    return float(np.std(x)) if len(x) else None

ROLL_EMPTY, ROLL_HIT, ROLL_MISS_MID, ROLL_MISS_NEVER, ROLL_WRONG = 0, 1, 2, 3, 4

@dataclass
class DynamicsResult:
    metrics: Dict[str, Any]
    notes: List[Dict[str, Any]]
    events: List[Dict[str, Any]]
    roll: np.ndarray
    control_timestep: float
    song: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)


class DynamicsTracker:
    def __init__(self, task, song: str = "") -> None:
        self._task = task
        self._song = song
        self._dt = float(task.control_timestep)
        self.reset()

    def reset(self) -> None:
        self._step = 0
        self._struck_in_run = np.zeros(NUM_KEYS, dtype=bool)
        self._in_run = np.zeros(NUM_KEYS, dtype=bool)
        self._run_start = np.zeros(NUM_KEYS, dtype=int)
        self._run_target = np.zeros(NUM_KEYS)
        self._run_achieved = np.full(NUM_KEYS, np.nan)
        self._run_qvel = np.full(NUM_KEYS, np.nan)
        self._run_strike_step = np.full(NUM_KEYS, -1)
        self._run_restrikes = np.zeros(NUM_KEYS, dtype=int)
        self._notes: List[Dict[str, Any]] = []
        self._events: List[Dict[str, Any]] = []
        self._roll: List[np.ndarray] = []
        self._fn_mid = 0
        self._fn_never = 0
        self._goal_frames = 0
        self._wrong_frames = 0

    @property
    def events(self) -> List[Dict[str, Any]]:
        return self._events

    def _close_run(self, k: int, end_step: int) -> None:
        achieved = self._run_achieved[k]
        self._notes.append(
            {
                "key": int(k),
                "start_step": int(self._run_start[k]),
                "end_step": int(end_step),
                "start_time": float(self._run_start[k] * self._dt),
                "target": float(self._run_target[k]),
                "achieved": None if np.isnan(achieved) else float(achieved),
                "strike_qvel": None
                if np.isnan(self._run_qvel[k])
                else float(self._run_qvel[k]),
                "strike_step": None
                if self._run_strike_step[k] < 0
                else int(self._run_strike_step[k]),
                "restrikes": int(self._run_restrikes[k]),
            }
        )

    def record_step(self) -> None:
        task = self._task
        step = self._step
        frame = task._t_idx - 1
        should = np.asarray(task._goal_current[:-1]) > 0
        act = np.asarray(task.piano.activation).astype(bool)
        midi = task.piano.midi_module
        ov = np.array(midi.onset_velocity, dtype=np.float64)
        oq = np.array(midi.onset_qvel, dtype=np.float64)
        targets = np.zeros(NUM_KEYS)
        for note in task._notes[frame]:
            targets[note.key] = note.velocity

        for k in np.flatnonzero(self._in_run & ~should):
            self._close_run(k, step)
        started = should & ~self._in_run
        self._run_start[started] = step
        self._run_target[started] = targets[started]
        self._run_achieved[started] = np.nan
        self._run_qvel[started] = np.nan
        self._run_strike_step[started] = -1
        self._run_restrikes[started] = 0
        self._in_run = should.copy()

        self._struck_in_run[~should] = False
        onset = ov > 0
        on = should & onset
        new = on & ~self._struck_in_run
        restrike = on & self._struck_in_run
        stray = onset & ~should
        self._struck_in_run |= on

        time = step * self._dt
        for k in np.flatnonzero(new):
            self._run_achieved[k] = ov[k]
            self._run_qvel[k] = oq[k]
            self._run_strike_step[k] = step
            self._events.append(
                dict(kind="first", step=step, time=time, key=int(k),
                     target=float(targets[k]), achieved=float(ov[k]), qvel=float(oq[k]))
            )
        for k in np.flatnonzero(restrike):
            self._run_restrikes[k] += 1
            self._events.append(
                dict(kind="restrike", step=step, time=time, key=int(k),
                     target=float(targets[k]), achieved=float(ov[k]), qvel=float(oq[k]))
            )
        for k in np.flatnonzero(stray):
            self._events.append(
                dict(kind="stray", step=step, time=time, key=int(k),
                     target=None, achieved=float(ov[k]), qvel=float(oq[k]))
            )

        miss = should & ~act
        miss_mid = miss & self._struck_in_run
        miss_never = miss & ~self._struck_in_run
        self._fn_mid += int(miss_mid.sum())
        self._fn_never += int(miss_never.sum())
        self._goal_frames += int(should.sum())
        wrong = act & ~should
        self._wrong_frames += int(wrong.sum())

        roll = np.full(NUM_KEYS, ROLL_EMPTY, dtype=np.int8)
        roll[should & act] = ROLL_HIT
        roll[miss_mid] = ROLL_MISS_MID
        roll[miss_never] = ROLL_MISS_NEVER
        roll[wrong] = ROLL_WRONG
        self._roll.append(roll)
        self._step += 1

    def finish(self) -> DynamicsResult:
        for k in np.flatnonzero(self._in_run):
            self._close_run(k, self._step)
        self._in_run[:] = False
        self._notes.sort(key=lambda n: (n["start_step"], n["key"]))
        roll = np.stack(self._roll) if self._roll else np.zeros((0, NUM_KEYS), np.int8)
        return DynamicsResult(
            metrics=self._compute_metrics(),
            notes=list(self._notes),
            events=list(self._events),
            roll=roll,
            control_timestep=self._dt,
            song=self._song,
        )

    def _compute_metrics(self) -> Dict[str, Any]:
        paired = [n for n in self._notes if n["achieved"] is not None]
        a = np.array([n["achieved"] for n in paired], dtype=np.float64)
        t = np.array([n["target"] for n in paired], dtype=np.float64)
        all_targets = np.array([n["target"] for n in self._notes], dtype=np.float64)
        err = a - t
        restrikes = [e for e in self._events if e["kind"] == "restrike"]
        strays = [e for e in self._events if e["kind"] == "stray"]
        qvel = np.array([n["strike_qvel"] for n in paired if n["strike_qvel"] is not None])

        mae = _mean(np.abs(err))
        rmse = float(np.sqrt(np.mean(err**2))) if len(err) else None
        frame_recall = (
            (self._goal_frames - self._fn_mid - self._fn_never) / self._goal_frames
            if self._goal_frames
            else None
        )
        vmin = piano_constants.MIN_MIDI_VELOCITY
        vmax = piano_constants.MAX_MIDI_VELOCITY

        m: Dict[str, Any] = {
            "velocity_mae": mae,
            "velocity_rmse": rmse,
            "velocity_rmse_over_mae": (rmse / mae) if mae else None,
            "velocity_bias": _mean(err),
            "loud_soft_gap": self._loud_soft_gap(paired, all_targets),
            "achieved_std": _std(a),
            "target_std": _std(t),
            "achieved_mean": _mean(a),
            "target_mean": _mean(t),
            "score_notes": len(self._notes),
            "first": len(paired),
            "notes_never_struck": len(self._notes) - len(paired),
            "restrikes": len(restrikes),
            "strays": len(strays),
            "stray_max_midi": max((e["achieved"] for e in strays), default=None),
            "goal_frames": self._goal_frames,
            "fn_mid": self._fn_mid,
            "fn_never": self._fn_never,
            "frame_recall": frame_recall,
            "wrong_key_frames": self._wrong_frames,
            "score_distinct_targets": int(len(np.unique(all_targets))),
            "achieved_percentiles": _percentiles(a),
            "frac_at_max_velocity": float(np.mean(a >= vmax)) if len(a) else None,
            "frac_at_min_velocity": float(np.mean(a <= vmin)) if len(a) else None,
            "strike_qvel_percentiles": _percentiles(qvel),
            "error_by_target_band": _error_by_band(t, a),
            "velocity_mapping": {
                "qvel_to_midi_lo": piano_constants.QVEL_TO_MIDI_LO,
                "qvel_to_midi_hi": piano_constants.QVEL_TO_MIDI_HI,
                "min_midi_velocity": vmin,
                "max_midi_velocity": vmax,
            },
        }
        return m

    def _loud_soft_gap(self, paired, all_targets) -> Optional[Dict[str, Any]]:
        if len(all_targets) == 0:
            return None
        if self._song in LOUD_SOFT_SPLITS:
            soft_below, loud_from = LOUD_SOFT_SPLITS[self._song]
            method = "fixed (per-song)"
        else:
            soft_below = float(np.quantile(all_targets, 1 / 3))
            loud_from = float(np.quantile(all_targets, 2 / 3))
            method = "score tertiles"
            if loud_from <= soft_below:
                return {"method": method, "soft_below": soft_below,
                        "loud_from": loud_from, "gap": None, "score_gap": None,
                        "note": "score has no loud/soft contrast"}
        soft_t = all_targets[all_targets < soft_below]
        loud_t = all_targets[all_targets >= loud_from]
        soft_a = [n["achieved"] for n in paired if n["target"] < soft_below]
        loud_a = [n["achieved"] for n in paired if n["target"] >= loud_from]
        gap = (np.mean(loud_a) - np.mean(soft_a)) if soft_a and loud_a else None
        score_gap = (np.mean(loud_t) - np.mean(soft_t)) if len(soft_t) and len(loud_t) else None
        return {
            "method": method,
            "soft_below": soft_below,
            "loud_from": loud_from,
            "gap": None if gap is None else float(gap),
            "score_gap": None if score_gap is None else float(score_gap),
            "n_soft": len(soft_a),
            "n_loud": len(loud_a),
            "achieved_soft_mean": _mean(soft_a),
            "achieved_loud_mean": _mean(loud_a),
        }


def _percentiles(x: np.ndarray) -> Optional[Dict[str, float]]:
    if len(x) == 0:
        return None
    qs = [5, 25, 50, 75, 95]
    return {f"p{q}": float(np.percentile(x, q)) for q in qs} | {
        "min": float(np.min(x)), "max": float(np.max(x))}


def _error_by_band(t: np.ndarray, a: np.ndarray) -> List[Dict[str, Any]]:
    out = []
    for lo in range(0, 128, TARGET_BAND_WIDTH):
        hi = lo + TARGET_BAND_WIDTH - 1
        mask = (t >= lo) & (t <= hi)
        if not mask.any():
            continue
        err = a[mask] - t[mask]
        out.append({"band": f"{lo}-{hi}", "n": int(mask.sum()),
                    "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err))})
    return out


def aggregate(metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean of each scalar metric over episodes (None/NaN values are skipped).

    Nested metrics (percentiles, bands, loud-soft gap) are taken from the first
    episode that has them (an episode with no strikes has None there).
    """
    if not metrics_list:
        return {}
    out: Dict[str, Any] = {}
    for k in metrics_list[0]:
        present = [m[k] for m in metrics_list if m.get(k) is not None]
        if any(isinstance(v, (dict, list)) for v in present):
            out[k] = next(v for v in present if isinstance(v, (dict, list)))
        else:
            vals = [v for v in present if not np.isnan(v)]
            out[k] = float(np.mean(vals)) if vals else None
    return out

_BLUE, _ORANGE, _AQUA = "#257de0", "#f47230", "#00b894"
_TEXT, _TEXT2, _GRID, _NEUTRAL, _NEUTRAL_FILL = "#191919", "#666666", "#e6e6e6", "#9c9c9c", "#efefef"


def _style(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_NEUTRAL)
    ax.tick_params(colors=_TEXT2, labelsize=9)
    ax.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(_TEXT2)
    ax.yaxis.label.set_color(_TEXT2)


def _title(fig, title: str, subtitle: str) -> None:
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=13, color=_TEXT, weight="bold")
    fig.text(0.01, 0.935, subtitle, ha="left", va="top", fontsize=9.5, color=_TEXT2)


def _fmt(x, nd=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def save_plots(
    result: DynamicsResult, out_dir: Path, title: str = "", windowed_mae: Optional[float] = None
) -> List[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
    except ImportError:
        print("matplotlib not installed: skipping plots (pip install matplotlib).")
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = result.metrics
    paired = [n for n in result.notes if n["achieved"] is not None]
    paths = []
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    song = f"{title} · " if title else ""

    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=150)
    fig.subplots_adjust(top=0.86, left=0.12, right=0.97, bottom=0.1)
    lim = (0, 130)
    ax.fill_between(lim, [lim[0] - 6.35, lim[1] - 6.35], [lim[0] + 6.35, lim[1] + 6.35],
                    color=_NEUTRAL_FILL, linewidth=0, label="within ±6 MIDI")
    ax.plot(lim, lim, color=_NEUTRAL, linewidth=1.2, linestyle="--", label="achieved = target")
    if paired:
        ax.scatter([n["target"] for n in paired], [n["achieved"] for n in paired],
                   s=42, color=_BLUE, edgecolor="white", linewidth=1.5, zorder=3,
                   label="first strike of a note")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Score target velocity (MIDI)")
    ax.set_ylabel("Achieved strike velocity (MIDI)")
    _style(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=_TEXT)
    _title(fig, "Strike velocity vs. score",
           f"{song}{m['first']}/{m['score_notes']} notes struck"
           + (f" · windowed MAE {_fmt(windowed_mae)}" if windowed_mae is not None else "")
           + f" · bias {_fmt(m['velocity_bias'])}")
    p = out_dir / "velocity_scatter.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
    fig.subplots_adjust(top=0.82, left=0.07, right=0.98, bottom=0.13)
    for n in paired:
        ax.plot([n["start_time"], n["strike_step"] * result.control_timestep],
                [n["target"], n["achieved"]], color=_GRID, linewidth=1, zorder=1)
    ax.scatter([n["start_time"] for n in result.notes], [n["target"] for n in result.notes],
               s=40, facecolor="white", edgecolor=_NEUTRAL, linewidth=1.5, zorder=2,
               label="score target (note start)")
    groups = [("first", _BLUE, "o", "first strike"), ("restrike", _ORANGE, "^", "re-strike"),
              ("stray", _AQUA, "X", "stray (key not in score)")]
    for kind, color, marker, label in groups:
        ev = [e for e in result.events if e["kind"] == kind]
        if ev:
            ax.scatter([e["time"] for e in ev], [e["achieved"] for e in ev], s=40,
                       color=color, marker=marker, edgecolor="white", linewidth=1,
                       zorder=3, label=f"{label} ({len(ev)})")
    ax.set_ylim(0, 130)
    ax.set_xlim(left=0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("MIDI velocity")
    _style(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=4, labelcolor=_TEXT,
              bbox_to_anchor=(1.0, 1.12))
    _title(fig, "Loudness over time",
           f"{song}restrikes {m['restrikes']} · strays {m['strays']} · notes never struck "
           f"{m['notes_never_struck']}")
    p = out_dir / "velocity_timeline.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    paths.append(p)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 5.6), dpi=150, sharex=True)
    fig.subplots_adjust(top=0.84, left=0.1, right=0.97, bottom=0.1, hspace=0.35)
    bins = np.arange(0, 129, 8)
    ax1.hist([n["target"] for n in result.notes], bins=bins, color=_NEUTRAL,
             edgecolor="white", linewidth=2)
    ax1.set_title("Score targets (all notes)", loc="left", fontsize=10, color=_TEXT)
    ax2.hist([n["achieved"] for n in paired], bins=bins, color=_BLUE,
             edgecolor="white", linewidth=2)
    ax2.set_title(
        f"Achieved first strikes · {_fmt(100 * (m['frac_at_max_velocity'] or 0), 0)}% at the "
        f"MIDI ceiling", loc="left", fontsize=10, color=_TEXT)
    for ax in (ax1, ax2):
        _style(ax)
        ax.set_ylabel("Notes")
    ax2.set_xlabel("MIDI velocity")
    ax2.set_xlim(0, 128)
    _title(fig, "Velocity distribution",
           f"{song}score std {_fmt(m['target_std'])} · achieved std {_fmt(m['achieved_std'])}")
    p = out_dir / "velocity_distribution.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    paths.append(p)

    roll = result.roll
    if roll.size:
        used = np.flatnonzero((roll != ROLL_EMPTY).any(axis=0))
        lo, hi = (max(int(used.min()) - 2, 0), min(int(used.max()) + 2, NUM_KEYS - 1)) if len(used) else (0, NUM_KEYS - 1)
        sub = roll[:, lo : hi + 1].T
        cmap = ListedColormap(["#ffffff", _BLUE, _ORANGE, _AQUA, _NEUTRAL])
        fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150)
        fig.subplots_adjust(top=0.8, left=0.07, right=0.98, bottom=0.12)
        T = roll.shape[0] * result.control_timestep
        ax.imshow(sub, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=4,
                  interpolation="nearest", extent=(0, T, lo - 0.5, hi + 0.5))
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Key (0 = lowest A)")
        _style(ax)
        ax.grid(False)
        counts = [(roll == c).sum() for c in (ROLL_HIT, ROLL_MISS_MID, ROLL_MISS_NEVER, ROLL_WRONG)]
        handles = [Patch(color=_BLUE, label=f"key down as scored ({counts[0]})"),
                   Patch(color=_ORANGE, label=f"missed, dropped mid-note ({counts[1]})"),
                   Patch(color=_AQUA, label=f"missed, not struck yet ({counts[2]})"),
                   Patch(color=_NEUTRAL, label=f"wrong key down ({counts[3]})")]
        ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=9, ncol=4,
                  labelcolor=_TEXT, bbox_to_anchor=(1.0, 1.14))
        _title(fig, "Key accuracy per frame",
               f"{song}frame recall {_fmt(m['frame_recall'], 3)} · counts are key-frames "
               f"(one per key per 50 ms step)")
        p = out_dir / "key_accuracy.png"
        fig.savefig(p, facecolor="white")
        plt.close(fig)
        paths.append(p)

    return paths

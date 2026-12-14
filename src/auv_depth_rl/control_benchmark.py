"""Compare feedback controllers and saved TD3 actors on one fixed-depth task."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import torch
import marinerobolab as lab

from .artifacts import load_td3_actor, write_csv
from .controllers import ADRCConfig, ADRCController, PDConfig, PDController
from .envs import DepthEnvConfig, DepthSingleEnv
from .envs.utils import IDX_PITCH, IDX_Q


class DepthPlant:
    """Positive-down depth in m, pitch in rad and pitch rate in rad/s."""
    def __init__(self, config):
        self.env = DepthSingleEnv(config=config, device="cpu")

    def _feedback(self, obs, reason=""):
        state = self.env.state
        return lab.Feedback(
            self.env.aim_depth, self.env.depth,
            {"pitch": float(state[IDX_PITCH]), "pitch_rate": float(state[IDX_Q])},
            reason, obs.numpy(),
        )

    def reset(self):
        return self._feedback(self.env.reset())

    def step(self, command):
        if abs(command) > 1:
            raise ValueError("Depth command must be normalized to [-1, 1]")
        obs, _, done, info = self.env.step(command)
        reason = ""
        if done:
            reason = next(key for key in ("invalid_state", "unsafe_depth", "success_hold",
                                          "timeout") if info[key])
        return self._feedback(obs, reason)


class DepthFeedback:
    """Keep each controller's public step/reset methods and sign convention."""
    def __init__(self, controller):
        self.controller = controller

    def reset(self, initial):
        if isinstance(self.controller, ADRCController):
            self.controller.reset(depth=initial.value, pitch=initial.signals["pitch"])
        else:
            self.controller.reset()

    def update(self, feedback, dt):
        return self.controller.step(
            target_depth=feedback.reference, depth=feedback.value, **feedback.signals
        )


def controllers(config, pd_gain=1.6, los_depth=5.0):
    # PDController subtracts pitch feedback. The simulation demo adds pitch and q.
    pd = PDConfig(depth_gain=pd_gain, pitch_gain=-4.0, pitch_rate_gain=-1.0)
    adrc = ADRCConfig(dt=config.dt, los_depth=los_depth,
                      stern_limit_deg=math.degrees(config.elevator_limit_rad))
    return {"PD": DepthFeedback(PDController(pd)), "ADRC": DepthFeedback(ADRCController(adrc))}


def compare(config, methods, seed=0):
    if config.fixed_target_depth is None or config.reference_depth_rate_mps != 0:
        raise ValueError("Comparison requires a constant depth target")
    if config.action_mode != "stern_direct":
        raise ValueError("Comparison requires direct normalized actions")
    runs = {}
    for name, method in methods.items():
        # Re-create the plant and replay the same CPU random sequence for each method.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            runs[name] = lab.run_controller(
                DepthPlant(config), method, dt=config.dt, max_steps=config.max_steps
            )
    return runs


def save_report(output, runs, settings):
    from matplotlib.figure import Figure

    output.mkdir(parents=True, exist_ok=True)
    common = min(len(run.samples) for run in runs.values())
    report = {"settings": settings, "common_steps": common, "methods": {}}
    rows = []
    fig = Figure(figsize=(10, 6), layout="constrained")
    depth, command = fig.subplots(2, sharex=True)
    for name, run in runs.items():
        report["methods"][name] = {
            "end_reason": run.reason, "steps": len(run.samples),
            "final_depth_m": run.samples[-1].value, "common": run.metrics(common),
            "full": run.metrics(),
        }
        for row in run.samples:
            rows.append(dict(method=name, time_s=row.time, target_m=row.reference,
                             depth_m=row.value, command=row.command))
        t = [r.time for r in run.samples]
        depth.plot(t, [r.value for r in run.samples], label=f"{name} · {run.reason}")
        command.plot(t, [r.command for r in run.samples])
    depth.axhline(rows[0]["target_m"], ls="--", color="black", label="Target")
    depth.invert_yaxis()
    depth.legend(fontsize=8)
    depth.set_ylabel("Depth (m)")
    command.set(xlabel="Time (s)", ylabel="Normalized command")
    for axis in (depth, command):
        axis.grid(alpha=0.2)
        axis.axvline(rows[common-1]["time_s"], ls=":", color="gray")
    fig.savefig(output / "tracking.png", dpi=140)
    write_csv(output / "tracking.csv", rows)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                         encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", default=[],
                        help="TD3 training directory, repeat for different seeds")
    parser.add_argument("--output_dir", type=Path, default=Path("runs/control"))
    parser.add_argument("--seed", type=int, default=0, help="environment seed")
    parser.add_argument("--pd-depth-gain", type=float, default=1.6)
    parser.add_argument("--adrc-los-depth", type=float, default=5.0)
    args = parser.parse_args(argv)
    if not all(math.isfinite(x) and x > 0 for x in (args.pd_depth_gain, args.adrc_los_depth)):
        parser.error("Expected positive finite controller parameters")
    config = None
    policies = {}
    for path in args.run:
        manifest = json.loads((path / "train_summary.json").read_text(encoding="utf-8"))
        saved = DepthEnvConfig(**manifest["env_config"])
        if config is not None and config != saved:
            parser.error("Actors must share a training environment configuration")
        config = saved
        label = f"TD3 seed {manifest['args']['seed']}"
        if label in policies or not manifest["artifacts"]["model_prefix"]:
            parser.error("Expected distinct seeds and saved final actors")
        policies[label] = lab.PolicyController(load_td3_actor(
            str(path / "td3_depth_final"), device="cpu"))
    if config is None:
        from .marinerobolab import DepthTask
        config = DepthTask().env.config
    methods = controllers(config, args.pd_depth_gain, args.adrc_los_depth)
    settings = {"env_config": asdict(config), "environment_seed": args.seed,
                "controllers": {k: asdict(v.controller.config) for k, v in methods.items()},
                "training_runs": [str(p) for p in args.run]}
    runs = compare(config, {**methods, **policies}, args.seed)
    report = save_report(args.output_dir, runs, settings)
    print(f"Common horizon: {report['common_steps']} steps")
    for name, row in report["methods"].items():
        print(f"{name}: {row['end_reason']} at {row['steps']} steps, "
              f"final={row['final_depth_m']:.3f} m, RMSE={row['common']['rmse']:.3f} m")

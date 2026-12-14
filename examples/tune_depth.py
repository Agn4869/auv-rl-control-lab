"""Compare PD gains on a fixed stage-1 task, without training or checkpoints."""
from auv_depth_rl.control_benchmark import compare, controllers, save_report
from auv_depth_rl.marinerobolab import DepthTask
from dataclasses import asdict
from pathlib import Path


def main():
    config = DepthTask().env.config
    variants = {f"PD kp={kp}": controllers(config, pd_gain=kp)["PD"]
                for kp in (0.8, 1.2, 1.6, 2.0)}
    report = save_report(Path("runs/pd-sweep"), compare(config, variants),
                         {"env_config": asdict(config), "environment_seed": 0,
                          "controllers": {k: asdict(v.controller.config)
                                          for k, v in variants.items()}})
    for name, result in report["methods"].items():
        common = result["common"]
        print(name, result["end_reason"], result["steps"],
              f"RMSE={common['rmse']:.3f} m, variation={common['command_variation']:.3f}")


if __name__ == "__main__":
    main()

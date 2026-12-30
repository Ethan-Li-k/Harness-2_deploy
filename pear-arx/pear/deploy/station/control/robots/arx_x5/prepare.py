"""Export a machine configuration and alignment evidence from an actual RoboDojo checkout."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def prepare(root: Path, destination: Path):
    root, destination = root.resolve(), destination.resolve()
    paths = {
        "evaluation": root / "env_cfg/arx_x5.yml",
        "robots": root / "env_cfg/robot/dual_x5.yml",
        "cameras": root / "env_cfg/camera/camera_config.yml",
        "camera_templates": root / "env_cfg/camera/template.py",
        "embodiment": root / "Assets/Robots/x5/robot_config.yml",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"RoboDojo runtime asset/config missing: {path}")
    evaluation, robots, cameras, embodiment = (
        yaml.safe_load(paths[name].read_text()) for name in ("evaluation", "robots", "cameras", "embodiment")
    )
    if evaluation["config"]["robot"] != "dual_x5" or evaluation["config"]["camera"] != "camera_config":
        raise ValueError("This adapter expects RoboDojo dual_x5 / camera_config")
    entries = robots["robots"]
    expected_positions = [[-0.3, -0.45, 0.765], [0.3, -0.45, 0.765]]
    if len(entries) != 2 or any(entry["robot_name"] != "x5" or entry.get("coupled") for entry in entries):
        raise ValueError("Expected two independent X5 arms")
    for entry, position in zip(entries, expected_positions, strict=True):
        if not np.allclose(entry["default_root_pos"], position) or not np.allclose(
            entry["default_root_rot"], [0.707, 0, 0, 0.707], atol=1e-4
        ):
            raise ValueError("RoboDojo base geometry differs from this adapter's shared frame")
    if embodiment["arm_joints_name"] != [f"joint{i}" for i in range(1, 7)] or embodiment["ee_link"] != "link6":
        raise ValueError("Unsupported X5 embodiment joint chain")
    urdf = (paths["embodiment"].parent / embodiment["urdf_path"]).resolve()
    if not urdf.is_file():
        raise FileNotFoundError(urdf)
    paths["urdf"] = urdf
    templates = {}
    for node in ast.parse(paths["camera_templates"].read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            templates[node.targets[0].id] = ast.literal_eval(node.value)
    report = {
        "sources": {
            name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in paths.items()
        },
        "world_bases": entries,
        "head_camera": cameras["cam_head"],
        "wrist_cameras": embodiment.get("camera"),
        "camera_templates": templates,
        "joint_order": embodiment["arm_joints_name"],
        "collect_hz": evaluation["observation"]["collect_freq"],
        "note": "Simulation camera extrinsics/intrinsics are alignment targets, not measurements of real cameras.",
    }
    if report["collect_hz"] != 25:
        raise ValueError("Expected RoboDojo 25 Hz observations")
    station = {
        "robot_class": "pear.deploy.station.control.robots.arx_x5.robot.ARXX5Robot",
        "run_dir": str(destination / "runs"),
        "robot": {"geometry": {"urdf": str(urdf)}},
        "default_model": "served",
        "models": {
            "served": {
                "label": "PEAR",
                "client_class": "pear.deploy.station.agent_loop.clients.vllm.VLLMClient",
                "client": {
                    "base_url": "http://127.0.0.1:18000/v1",
                    "model": "qwen3_8_27b",
                    "cloud_recording": True,
                    "context_limit": 65536,
                    "max_images": 128,
                    "max_output_tokens": 16384,
                },
                "timeout_s": 300,
            }
        },
    }
    destination.mkdir(parents=True, exist_ok=True)
    # Do not overwrite a machine's calibration or model endpoint on a second export.
    for name in ("station.yaml", "robodojo_alignment.json"):
        if (destination / name).exists():
            raise FileExistsError(destination / name)
    (destination / "station.yaml").write_text(yaml.safe_dump(station, sort_keys=False))
    (destination / "robodojo_alignment.json").write_text(json.dumps(report, indent=2) + "\n")
    return station


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robodojo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.robodojo_root, args.output)
    print(args.output / "station.yaml")


if __name__ == "__main__":
    main()

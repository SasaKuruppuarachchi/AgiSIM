#!/usr/bin/env python3
"""Clean host bootstrap for the canonical Agipix Isaac Sim example.

This wrapper deliberately imports only the Python standard library. It clears
host ROS/Python library overlays, sources the Isaac-bundled ROS environment,
then starts the unchanged ``8_agipix.py`` example in Isaac's Python runtime.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import shlex
import sys


AGISIM_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_SCRIPT = AGISIM_ROOT / "examples" / "8_agipix.py"
PEGASUS_EXTENSION = AGISIM_ROOT / "extensions" / "pegasus.simulator"
PEGASUS_PARAMS = PEGASUS_EXTENSION / "pegasus" / "simulator" / "params.py"
PEGASUS_ASSETS = PEGASUS_EXTENSION / "pegasus" / "simulator" / "assets"
ISAAC_ROS_ENV_SCRIPT = AGISIM_ROOT / "scripts" / "isaac_ros_env.sh"
# Release AgiSIM is validated on; keep in step with scripts/isaacsim_release.sh.
ISAACSIM_RELEASE_PATH = Path.home() / "isaacsim-6.3.0"
DEFAULT_ISAACSIM_PATH = Path.home() / "isaacsim"
DEFAULT_PX4_DIR = Path.home() / "PX4-Autopilot"


def _asset_root() -> Path:
    """Local asset pack: ISAACSIM_ASSET_ROOT, else the pack of this Isaac release, else the other one."""
    if os.environ.get("ISAACSIM_ASSET_ROOT"):
        return Path(os.environ["ISAACSIM_ASSET_ROOT"]).expanduser()
    packs = [Path.home() / "isaac_sim_assets" / folder / "Isaac" / version
             for version in (("6.3", "6.0") if _isaac_version(_isaac_paths()[0]) >= (6, 3) else ("6.0", "6.3"))
             for folder in ("Assets", "assets")]
    return next((pack for pack in packs if (pack / "Isaac").is_dir()), packs[0])


PX4_DEFAULTS = {
    "PX4_UXRCE_DDS_NS": "",
    "PX4_UXRCE_DDS_PORT": "8888",
    "PX4_PARAM_EKF2_HGT_REF": "3",
    "PX4_PARAM_EKF2_EV_CTRL": "15",
    "PX4_PARAM_EKF2_GPS_CTRL": "0",
    "PX4_PARAM_EKF2_MAG_TYPE": "6",
    "PX4_PARAM_MIS_TAKEOFF_ALT": "1.3",
    "PX4_PARAM_SIM_BAT_DRAIN": "0",
    "AGIPIX_CPU_THREADS": "8",
    "AGIPIX_PHYSICS_THREADS": "0",
}

CLEAN_ENV_KEYS = (
    "PYTHONPATH",
    "PYTHONHOME",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "AMENT_PREFIX_PATH",
    "COLCON_PREFIX_PATH",
    "CMAKE_PREFIX_PATH",
    "ROS_VERSION",
    "ROS_PYTHON_VERSION",
    "ROS_DISTRO",
)


def _flat_environment_assets() -> dict[str, Path]:
    """Read Pegasus' flat-world table without importing Isaac/Pegasus modules."""
    if not PEGASUS_PARAMS.is_file():
        raise RuntimeError(f"Pegasus environment table not found: {PEGASUS_PARAMS}")
    tree = ast.parse(PEGASUS_PARAMS.read_text(encoding="utf-8"), filename=str(PEGASUS_PARAMS))
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not any(isinstance(target, ast.Name) and target.id == "FLAT_ENVIRONMENTS"
                   for target in targets):
            continue
        mapping = node.value
        if not isinstance(mapping, ast.Dict):
            raise RuntimeError("Pegasus FLAT_ENVIRONMENTS is not a literal mapping")
        result: dict[str, Path] = {}
        for key, value in zip(mapping.keys, mapping.values):
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                raise RuntimeError("Pegasus FLAT_ENVIRONMENTS contains a nonliteral key")
            if (not isinstance(value, ast.BinOp) or not isinstance(value.op, ast.Add) or
                    not isinstance(value.left, ast.Name) or value.left.id != "WORLDS_ASSETS" or
                    not isinstance(value.right, ast.Constant) or
                    not isinstance(value.right.value, str)):
                raise RuntimeError(
                    f"Unsupported Pegasus asset expression for environment {key.value!r}"
                )
            result[key.value] = PEGASUS_ASSETS / "Worlds" / value.right.value.lstrip("/")
        if not result:
            raise RuntimeError("Pegasus FLAT_ENVIRONMENTS is empty")
        return result
    raise RuntimeError("Pegasus params.py has no FLAT_ENVIRONMENTS mapping")


def _positive_seconds(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("physics dt must be a finite positive number of seconds") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("physics dt must be a finite positive number of seconds")
    return parsed


def _nonnegative_id(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("vehicle id must be a nonnegative integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("vehicle id must be a nonnegative integer")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    environments = _flat_environment_assets()
    parser = argparse.ArgumentParser(
        description="Launch the canonical Agipix Isaac Sim example with a clean host ROS environment.",
        epilog="Additional Isaac Kit arguments are passed through after the standard options.",
    )
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--headless", dest="headless", action="store_true",
                         help="Run without the Isaac Sim window (default).")
    display.add_argument("--gui", dest="headless", action="store_false",
                         help="Show the Isaac Sim window.")
    parser.set_defaults(headless=True)
    parser.add_argument("--leds", action="store_true",
                        help="Enable white front/red rear navigation lights on the guard corners (default: off).")
    parser.add_argument("--livox-imu", action="store_true",
                        help="Publish an emulated Livox Mid-360 IMU on /<ns>/livox/imu (200 Hz, lidar axes, g units; default: off).")
    parser.add_argument("--flow", action="store_true",
                        help="Emulate the ARK Flow MR (PAA3905 flow + AFBR-S50 ToF) into PX4 and apply its "
                             "EKF2/SENS_FLOW parameter set (examples/agipix_flow.py; default: off).")
    parser.add_argument("--chase-cam", action=argparse.BooleanOptionalAction, default=True,
                        help="Follow travel direction in the GUI viewport (default: on; ignored headless). "
                             "Tune view/filter defaults in agipix_chase_camera.ChaseCameraSettings.")
    parser.add_argument("--splat-mode", action="store_true",
                        help="Replace RealSense with the four OV9782-W fisheyes (AGIPIX_CAMERA_MOUNTS: landing_gear "
                             "(default) or setting_h) and a stitched 10 Hz panorama preview.")
    parser.add_argument("--save-splat", action="store_true",
                        help="Write the full-resolution splat dataset to disk (default: off; requires --splat-mode).")
    parser.add_argument("--splat-depth", action="store_true",
                        help="Also save float32 optical-axis depth in metres (.npy); requires --save-splat.")
    parser.add_argument("--splat-out", type=Path,
                        help="New dataset directory; requires --save-splat "
                             "(default: ~/agipix_splat/<environment>_<timestamp>).")
    parser.add_argument("--video-view", choices=("auto", "close"), default="auto",
                        help="Chase view of --record-video: auto (by environment) or close behind the drone (fast flight).")
    parser.add_argument("--record-video", type=Path, metavar="DIR",
                        help="Record a 10 Hz chase view plus the four onboard cameras into a new DIR "
                             "(requires --splat-mode; compose with examples/agipix_video_compose.py).")
    parser.add_argument("--namespace", default="drone", help="Vehicle namespace prefix (default: drone).")
    parser.add_argument("--id", dest="vehicle_id", type=_nonnegative_id, default=0,
                        help="Vehicle ID appended to namespace (default: 0).")
    parser.add_argument("--environment", choices=tuple(environments), default="AKW_C",
                        help="Pegasus flat environment (default: AKW_C).")
    parser.add_argument("--wind", type=Path, metavar="FILE",
                        help="Wind force field: JSON with mean wind, gusts, events and zones "
                             "(examples/agipix_wind.py; default: still air).")
    parser.add_argument("--ground-effect", nargs="?", const="", metavar="FILE",
                        help="Extra rotor thrust close to surfaces; optional JSON with settings "
                             "(examples/agipix_ground_effect.py; default: off).")
    parser.add_argument("--px4-dir", type=Path, default=DEFAULT_PX4_DIR,
                        help="PX4 source/build directory (default: ~/PX4-Autopilot).")
    parser.add_argument("--physics-dt", type=_positive_seconds, default=0.004,
                        help="Physics timestep in seconds (default: 0.004, 250 Hz).")
    parser.add_argument("--lidar-timestamps", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable per-point lidar timestamps (default: enabled).")
    parser.add_argument("--lidar-profile", choices=("Mid_360", "Mid_360_NR"),
                        help="Mid_360_NR: the real sensor's non-repetitive scan, needs Isaac Sim 6.3 (default there); "
                             "Mid_360: 40-line rotary approximation (default on older releases).")
    dry_run = parser.add_mutually_exclusive_group()
    dry_run.add_argument("--preflight", action="store_true",
                         help="Check local paths and print launch settings without starting Isaac Sim.")
    dry_run.add_argument("--print-command", action="store_true",
                         help="Print the clean-environment launch command without executing it.")
    return parser


def _isaac_paths() -> tuple[Path, Path]:
    # AGISIM_ISAACSIM_PATH, else the validated release, else ISAACSIM_PATH (which other projects may point elsewhere).
    release = ISAACSIM_RELEASE_PATH if (ISAACSIM_RELEASE_PATH / "python.sh").is_file() else None
    isaac_root = Path(os.environ.get("AGISIM_ISAACSIM_PATH") or release or os.environ.get("ISAACSIM_PATH")
                      or DEFAULT_ISAACSIM_PATH).expanduser()
    return isaac_root, isaac_root / "python.sh"


def _isaac_ros_distro(isaac_root: Path) -> str:
    """Bundled ROS 2 distribution: Humble where Isaac still ships it (<= 6.2), else Jazzy (6.3 dropped Humble).

    The Agipix container stays on Humble; Jazzy reaches it over CycloneDDS.
    """
    requested = os.environ.get("ISAACSIM_ROS_DISTRO")
    if requested:
        return requested
    return "humble" if (isaac_root / "exts/isaacsim.ros2.core/humble/lib").is_dir() else "jazzy"


def _isaac_version(isaac_root: Path) -> tuple[int, ...]:
    """(major, minor) of the install, () if unknown."""
    try:
        return tuple(int(part) for part in (isaac_root / "VERSION").read_text().split("-")[0].split(".")[:2])
    except (OSError, ValueError):
        return ()


def _canonical_args(args: argparse.Namespace, passthrough: list[str]) -> list[str]:
    argv = [
        str(CANONICAL_SCRIPT),
        "--environment", args.environment,
        "--namespace", args.namespace,
        "--id", str(args.vehicle_id),
        "--px4-dir", str(args.px4_dir.expanduser().resolve()),
        "--physics-dt", format(args.physics_dt, ".12g"),
    ]
    if args.headless:
        argv.append("--headless")
    if args.leds:
        argv.append("--leds")
    if args.livox_imu:
        argv.append("--livox-imu")
    if args.flow:
        argv.append("--flow")
    if args.wind is not None:
        argv.extend(["--wind", str(args.wind.expanduser().resolve())])
    if args.ground_effect is not None:
        argv.append("--ground-effect")
        if args.ground_effect:
            argv.append(str(Path(args.ground_effect).expanduser().resolve()))
    if not args.chase_cam:
        argv.append("--no-chase-cam")
    if args.lidar_timestamps:
        argv.append("--lidar-timestamps")
    argv.extend(["--lidar-profile", args.lidar_profile])
    if args.splat_mode:
        argv.append("--splat-mode")
        if args.save_splat:
            argv.append("--save-splat")
        if args.splat_depth:
            argv.append("--splat-depth")
        if args.splat_out is not None:
            argv.extend(["--splat-out", str(args.splat_out.expanduser().resolve())])
        if args.record_video is not None:
            argv.extend(["--record-video", str(args.record_video.expanduser().resolve()), "--video-view", args.video_view])
    # Match the successful Flight 26 Isaac renderer/asset-root settings.
    argv.extend([
        "--/renderer/multiGpu/enabled=false",
        "--/renderer/multiGpu/autoEnable=false",
        f"--/persistent/isaac/asset_root/default={_asset_root()}",
    ])
    argv.extend(passthrough)
    return argv


def _launch_plan(args: argparse.Namespace, passthrough: list[str]) -> tuple[list[str], dict[str, str], dict[str, object]]:
    environments = _flat_environment_assets()
    environment_asset = environments[args.environment]
    isaac_root, isaac_python = _isaac_paths()
    px4_dir = args.px4_dir.expanduser().resolve()
    if args.lidar_profile is None:
        args.lidar_profile = "Mid_360_NR" if _isaac_version(_isaac_paths()[0]) >= (6, 3) else "Mid_360"
    canonical_args = _canonical_args(args, passthrough)
    shell_script = (
        'source "$ISAAC_ROS_ENV_SCRIPT" && '
        'export PYTHONPATH="$PEGASUS_SIMULATOR_PATH" && '
        'exec "$ISAACSIM_PATH/python.sh" "$CANONICAL_SCRIPT" "$@"'
    )
    argv = ["bash", "-c", shell_script, "agipix-launch", *canonical_args[1:]]
    env = os.environ.copy()
    for key in CLEAN_ENV_KEYS:
        env.pop(key, None)
    env.update(PX4_DEFAULTS)
    # An explicit PX4_PARAM_* in the caller's environment wins over the sim default (as the --flow
    # parameter set does in 8_agipix.py), so a test can boot PX4 with e.g. another EKF2_HGT_REF.
    param_overrides = {key: os.environ[key] for key in PX4_DEFAULTS
                       if key.startswith("PX4_PARAM_") and key in os.environ}
    env.update(param_overrides)
    env.update({
        "ISAACSIM_PATH": str(isaac_root),
        "ISAAC_ROS_ENV_SCRIPT": str(ISAAC_ROS_ENV_SCRIPT),
        "PEGASUS_SIMULATOR_PATH": str(PEGASUS_EXTENSION),
        "CANONICAL_SCRIPT": str(CANONICAL_SCRIPT),
        # Per-machine override keeps a desk sim off the drone's domain (5).
        "ROS_DOMAIN_ID": os.environ.get("AGIPIX_ROS_DOMAIN_ID", "5"),
        "ROS_LOCALHOST_ONLY": "0",
        "ISAACSIM_ROS_DISTRO": _isaac_ros_distro(isaac_root),
        "ISAACSIM_ROS_RMW": "rmw_cyclonedds_cpp",
    })
    info: dict[str, object] = {
        "environment": args.environment,
        "environment_asset": str(environment_asset),
        "environment_asset_exists": environment_asset.is_file(),
        "vehicle": f"{args.namespace}{args.vehicle_id}",
        "namespace": args.namespace,
        "vehicle_id": args.vehicle_id,
        "headless": args.headless,
        "chase_cam": not args.headless and args.chase_cam,
        "physics_dt": args.physics_dt,
        "lidar_timestamps": args.lidar_timestamps,
        "lidar_profile": args.lidar_profile,
        "ros_domain_id": int(os.environ.get("AGIPIX_ROS_DOMAIN_ID", "5")),
        "flight_loop": "native C++ on the separate ROS 2 mission stack; no Python flight loop",
        "isaac_python": str(isaac_python),
        "isaac_ros_distro": _isaac_ros_distro(isaac_root),
        "px4_dir": str(px4_dir),
        "canonical_script": str(CANONICAL_SCRIPT),
        "isaac_ros_env_script": str(ISAAC_ROS_ENV_SCRIPT),
        "pegasus_python_path": str(PEGASUS_EXTENSION),
        "px4_defaults": PX4_DEFAULTS,
        "px4_param_overrides": param_overrides,
        "kit_args": canonical_args[canonical_args.index("--/renderer/multiGpu/enabled=false"):],
    }
    if args.leds:
        info["leds"] = True
    if args.livox_imu:
        info["livox_imu"] = True
    if args.flow:
        info["flow"] = True
    if args.wind is not None:
        info["wind"] = str(args.wind.expanduser().resolve())
    if args.ground_effect is not None:
        info["ground_effect"] = str(Path(args.ground_effect).expanduser().resolve()) if args.ground_effect else "default"
    if args.splat_mode:
        info.update(splat_mode=True, save_splat=args.save_splat, splat_depth=args.splat_depth,
                    splat_out=(str(args.splat_out.expanduser().resolve()) if args.splat_out is not None
                               else f"~/agipix_splat/{args.environment}_<timestamp>") if args.save_splat else None)
    return argv, env, info


def _preflight_errors(info: dict[str, object]) -> list[str]:
    _, isaac_python = _isaac_paths()
    required_files = (CANONICAL_SCRIPT, ISAAC_ROS_ENV_SCRIPT, isaac_python,
                      Path(str(info["environment_asset"])),
                      Path(str(info["px4_dir"])) / "build/px4_sitl_default/bin/px4")
    errors = [f"required path missing: {path}" for path in required_files if not path.exists()]
    isaac_root, _ = _isaac_paths()
    rmw_library = (isaac_root / "exts/isaacsim.ros2.core" / _isaac_ros_distro(isaac_root)
                   / "lib/librmw_cyclonedds_cpp.so")
    if info.get("wind") and not Path(str(info["wind"])).is_file():
        errors.append(f"wind file missing: {info['wind']}")
    if info.get("ground_effect", "default") != "default" and not Path(str(info["ground_effect"])).is_file():
        errors.append(f"ground effect file missing: {info['ground_effect']}")
    if not rmw_library.is_file():
        errors.append(f"Isaac-bundled ROS middleware library missing: {rmw_library}")
    if info["lidar_profile"] == "Mid_360_NR":
        version = _isaac_version(isaac_root)
        if version and version < (6, 3):
            errors.append(f"--lidar-profile Mid_360_NR needs Isaac Sim 6.3 or later, found {version[0]}.{version[1]}")
    if not PEGASUS_EXTENSION.is_dir():
        errors.append(f"Pegasus extension missing: {PEGASUS_EXTENSION}")
    if not str(info["namespace"]).strip():
        errors.append("namespace must not be empty")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args, passthrough = parser.parse_known_args(argv)
    if not args.splat_mode and (args.save_splat or args.splat_depth or args.splat_out is not None):
        parser.error("--save-splat, --splat-depth and --splat-out require --splat-mode")
    if not args.save_splat and (args.splat_depth or args.splat_out is not None):
        parser.error("--splat-depth and --splat-out require --save-splat")
    if not args.namespace.strip():
        parser.error("--namespace must not be empty")
    command, env, info = _launch_plan(args, passthrough)

    if args.preflight:
        errors = _preflight_errors(info)
        print(json.dumps({"ok": not errors, "errors": errors, **info}, indent=2))
        return 0 if not errors else 2
    if args.print_command:
        print(json.dumps(info, indent=2))
        print("\nLaunch command (cleaned environment):")
        print(shlex.join(command))
        print("Environment overrides:")
        for key in sorted(set(PX4_DEFAULTS) | {
            "ISAACSIM_PATH", "ISAAC_ROS_ENV_SCRIPT", "PEGASUS_SIMULATOR_PATH",
            "CANONICAL_SCRIPT", "ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY",
            "ISAACSIM_ROS_DISTRO", "ISAACSIM_ROS_RMW",
        }):
            print(f"{key}={env.get(key, '')}")
        print("Unset before sourcing Isaac ROS:")
        print(" ".join(CLEAN_ENV_KEYS))
        return 0

    errors = _preflight_errors(info)
    if errors:
        parser.error("preflight failed: " + "; ".join(errors))
    os.execvpe(command[0], command, env)
    return 127


if __name__ == "__main__":
    raise SystemExit(main())

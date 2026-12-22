# Agipix runtime performance

`isaac_run 8_agipix.py` uses 8 Kit/TBB threads and 0 PhysX worker threads for the single-vehicle CPU physics workload. Zero workers keeps physics on the calling thread; it does not disable physics. Physics defaults to 250 Hz, rendering remains 30 Hz, and sensors and PX4 remain enabled.

Set the physics timestep in seconds with `--physics-dt` (default `0.004`):

```bash
isaac_run 8_agipix.py --physics-dt 0.005  # 200 Hz physics
```

Override the defaults when measuring another machine or a larger scene:

```bash
AGIPIX_CPU_THREADS=32 AGIPIX_PHYSICS_THREADS=8 isaac_run 8_agipix.py
```

The example restores the previous persistent PhysX worker setting on normal shutdown and exceptions handled by `main`. A forcibly terminated process cannot guarantee cleanup. Code that imports the example and owns its application loop should call `restore_thread_settings()` before closing `simulation_app`.

Multirotors use `MultirotorTensors` to own public PhysX simulation, rigid-body and articulation views for each play session. Force, torque, position and index buffers are reused. Body positions and velocities are read directly from tensors; attitude retains the existing USD read. Local force frames, rotor drive targets, timestep and control logic are unchanged. Views are discarded on stop and recreated on play. The adapter validates rigid-body ordering before enabling the fast path.

Unsupported physics engines, GPU tensor pipelines or failed adapter initialization retain the prim-wrapper path and issue a warning. Set `MultirotorConfig.use_runtime_tensors = False` on the configuration instance before creating a vehicle to explicitly use wrappers for comparison. The optimization currently targets CPU PhysX and does not implement a GPU-resident control loop.

Validation scripts:

```bash
isaac_run tests/isaacsim/test_multirotor_batching.py
isaac_run tests/isaacsim/performance/probe.py \
  --output /tmp/agipix-production-tensors \
  --log /tmp/agipix-production-tensors.log \
  --seconds 30 --windows 3 --profile-seconds 0 \
  > /tmp/agipix-production-tensors.log 2>&1
```

Run from the repository root for these validation commands. The regression compares the tensor path against scalar wrapper calls for tilted initial attitude and unequal rotor forces, including accelerations, joint velocities and two play/stop cycles. The benchmark waits for PX4 readiness and warmup, records effective thread settings and tensor activation, and measures the full stationary workload. Flight and active ROS consumers must be validated separately. Historical `--tensor-fast` results used a private-handle prototype; that flag is unnecessary for the production implementation.

## ROS versions of Isaac Sim and the container

The Agipix container uses ROS 2 Humble. `scripts/isaac_ros_env.sh` selects the ROS 2 libraries bundled with Isaac Sim: Humble where Isaac Sim still ships it (up to 6.2), otherwise Jazzy. It removes stale ROS library paths, keeps `ROS_DOMAIN_ID` and uses CycloneDDS. `isaac_run` (`scripts/isaac_run.sh`) and `examples/8_agipix_launch.py` both source it.

With Jazzy, 12 message types used by AgiSIM (point clouds with per-point time, images, IMU, odometry, TF, clock, ...) arrive field-identical in both directions. ROS's node-discovery record changed after Humble and is not exchanged; see `scripts/cyclonedds_isaac_jazzy.xml`.

```bash
ISAACSIM_ROS_DISTRO=jazzy isaac_run 8_agipix.py                # force a distribution
ISAACSIM_ROS_RMW=rmw_fastrtps_cpp isaac_run 8_agipix.py        # Fast DDS, for comparison only
```

## Mid-360 lidar profiles

`--lidar-profile` selects the scan of the simulated Livox Mid-360:

| | `Mid_360_NR` (default on Isaac Sim 6.3) | `Mid_360` (default on older releases) |
|---|---|---|
| Scan pattern | the real sensor's two-motor pattern, fitted to our recordings (0.02° median, 0.09° p95) | 40 fixed lines with 0.5° random jitter |
| Laser shots per second | 200,000, as the real sensor | 310,400 |
| Points per 0.1 s scan, on the ground in AKW_C | 14,400 | 22,000 |
| Range noise at 4 / 10 / 20 / 30 m | 3.7 / 7.4 / 13 / 18 mm (our sensor: 4 / 7 / 13 / 20 mm) | about 5 mm |
| Pattern repeats after | 6 s | - |

- The scan model is `mid360_scan.py` + `mid360_scan.json`; `mid360_profile.py` writes it to the USD stage. Both are in
  `extensions/pegasus.simulator/pegasus/simulator/logic/graphical_sensors/`.
- Point times are correct while the drone moves: 0.3 to 3.5 mm error up to 4 m/s and 6 rad/s. This needs motion BVH, which is
  off in `HV22_FOREST` and `DEAD_WOOD`: do not judge odometry accuracy there.
- Not simulated: dark or distant surfaces always return a point (RTX has no range-dependent reflectivity limit), and nothing
  closer than 0.4 m is returned (the real sensor starts at 0.1 m).

## Firing cadence of the old `Mid_360` profile

The bundled rotary approximation uses `patternFiringRateHz=7760` and
`scanRateBaseHz=10`, giving 776 firing ticks per scan. NVIDIA recommends a firing
rate divisible by the scan rate because the rotary scheduler uses integer ticks
([sensor configuration reference](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.common/latest/spec_sheet_configuration.html)).
The previous 7761 Hz setting reproduced a complete loss of native sensor output
at 216.8 simulation seconds in three full-stack runs, including a diagnostic run
that retained invalid returns. The 7760 Hz profile continued publishing through 956 simulation seconds
(22.3 wall minutes), including dynamic exploration and ground operation. This changes the firing cadence by approximately 0.013%; physics,
rendering and the 10 Hz lidar publication rate remain unchanged.

The setup script copies the profile into the configured Isaac Sim asset root.
Existing installations need that updated asset as well as the repository change;
changing only a ROS subscriber or middleware cannot repair empty native output.
The full-stack measurements and remaining autonomy/performance issues are in
`tests/isaacsim/full_stack_2026-10-02/` in the test workspace.

# AgiSIM Simulator

AgiSIM is an open-source NVIDIA Omniverse-based Unmanned Aerial System (UAS) simulation platform designed for software-in-the-loop (SIL) testing of autonomous flight controllers. AgiSIM is based on [Pegasus Simulator](https://github.com/PegasusSimulator/PegasusSimulator) project. but adds following key features:

- Runs on Isaac Sim 6.3 (validated on 6.3.0; Isaac Sim 6.0.1 still works)
- Custom sensors with realistic physics
- Livox Mid-360 with the real sensor's non-repetitive scan pattern and per-point time ([details](examples/AGIPIX_PERFORMANCE.md#mid-360-lidar-profiles))
- Enhanced GUI with more control over the simulation
- Added support for Micro-ROS
- Testing environment for the "AgiPix" project
- Agipix drone digital twin

![AgiSim Simulator](./assets/images/sim_test_hospital.png)

# Setting Up the AgiSIM Simulation Environment

### Prerequisites for the host PC
- Ubuntu 24.04 (Isaac Sim 6.3 no longer supports 22.04)
- NVIDIA RTX GPU with 16 GB of memory or more; 32 GB of RAM or more
- NVIDIA driver: 595.58.03 is the version NVIDIA tested with 6.3. AgiSIM was validated on 580.196.07.
- Disk: 26 GB for Isaac Sim and about 100 GB for the asset pack, plus about 170 GB of temporary space for the downloads (can be another disk)
- `curl`, `unzip`, `tmux`

You do not need ROS 2 on the host. Isaac Sim brings its own ROS 2 libraries, and the autonomy stack runs in the
[agidocker](https://github.com/SasaKuruppuarachchi/agidocker) container.

### 1. Get AgiSIM
```bash
cd ~ && git clone https://github.com/SasaKuruppuarachchi/AgiSIM.git --recursive
```

### 2. Install Isaac Sim 6.3
```bash
cd ~/AgiSIM
scripts/install_isaacsim.sh --with-assets      # add --downloads /path/on/another/disk if space is short
echo 'source ~/AgiSIM/scripts/isaac_run.sh' >> ~/.bashrc && source ~/.bashrc
```
The script downloads Isaac Sim, checks its MD5, extracts it to `~/isaacsim-6.3.0`, points it at the local asset pack,
registers the Mid-360 lidar and installs the Pegasus extension. It can be run again after an interruption.

- **Asset pack already on disk?** Leave out `--with-assets`. The pack in `~/isaac_sim_assets` is used, or set
  `ISAACSIM_ASSET_ROOT`. The 6.0 pack works with 6.3 too.
- **Isaac Sim already installed?** Run `scripts/setup_isaacsim.sh --path DIR` to do only the AgiSIM part.
- **Another Isaac Sim version for other projects?** Both can stay installed. AgiSIM uses `AGISIM_ISAACSIM_PATH` if it is set,
  then `~/isaacsim-6.3.0`, then `ISAACSIM_PATH`.

> [!NOTE]
> The first start compiles shaders for about 10 minutes, and the first `--splat-mode` start for about 5 more. The
> simulation looks frozen and PX4 prints `poll timeout` meanwhile. Later starts take about 15 seconds.

### 3. PX4 and QGroundControl
### QGroundControl (for PX4)
&emsp; Follow the latest instructions at the [official page](https://docs.qgroundcontrol.com/master/en/qgc-user-guide/getting_started/download_and_install.html)

```bash
sudo usermod -aG dialout "$(id -un)"
```
(Optional) Disable ModemManager On some Ubuntu-based systems, ModemManager can claim serial ports that QGC needs. If you don't use it elsewhere, mask or remove it.
```bash
# preferred: stop and mask the service
sudo systemctl mask --now ModemManager.service

# or, if you’d rather remove the package
sudo apt remove --purge modemmanager
```
On the command prompt, enter:
```bash
sudo apt install gstreamer1.0-plugins-bad gstreamer1.0-libav gstreamer1.0-gl -y
sudo apt install libfuse2 -y
sudo apt install libxcb-xinerama0 libxkbcommon-x11-0 libxcb-cursor-dev -y
```
To install QGroundControl:

1. Download [QGroundControl-x86_64.AppImage](https://d176tv9ibo4jno.cloudfront.net/latest/QGroundControl-x86_64.AppImage).

2. Make the AppImage executable

```bash
chmod +x QGroundControl-x86_64.AppImage
./QGroundControl-x86_64.AppImage
```

### PX4 firmware

```bash
# Linux packages
sudo apt install git make cmake python3-pip

# Python packages
pip install kconfiglib jinja2 empy jsonschema pyros-genmsg packaging toml numpy future

cd $HOME
git clone https://github.com/PX4/PX4-Autopilot.git -b v1.17.0 --recursive
cd PX4-Autopilot
make px4_sitl_default none
```
if PX4 launched properly you can exit out of it.
&emsp; For further information [visit here](https://docs.px4.io/main/en/dev_setup/building_px4.html)

##### (Optional) If an `externally-managed-environment` Use an venv
```bash
sudo apt install python3-venv python3-pip python3-full
cd PX4-Autopilot
# setup and activate venv
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install empy jinja2 numpy toml pyyaml packaging
# install and fix python deps
pip install kconfiglib jinja2 empy jsonschema pyros-genmsg packaging toml numpy future
pip uninstall empy
pip install empy==3.3.4
# Build Px4 
make clean
make px4_sitl_default none
```

To synchronise the time stamps with the simulator we need to set the parameter [UXRCE_DDS_SYNCT](https://docs.px4.io/main/en/advanced_config/parameter_reference.html#UXRCE_DDS_SYNCT) to `false`. To do that,
1. Open the rcS file at `/PX4-Autopilot/ROMFS/px4fmu_common/init.d-posix/rcS`
2. Paste the following lines before `#Autostart ID` (5 is the `ROS_DOMAIN_ID` that AgiSIM and the Agipix stack use)
```bash
param set-default UXRCE_DDS_SYNCT 0
param set-default UXRCE_DDS_DOM_ID 5
```
3. Rebuild the firmware
```bash
cd $HOME
cd PX4-Autopilot
make px4_sitl_default none
```
4. Make sure to set the parameter `use_sim_time` (of each ROS2 node) to `true`

## Running the Simulation

1. Start the simulator:
   ```bash
   cd ~/AgiSIM
   python3 examples/8_agipix_launch.py --environment AKW_C             # no window
   python3 examples/8_agipix_launch.py --environment AKW_C --gui       # with the Isaac Sim window
   python3 examples/8_agipix_launch.py --help                          # environments, cameras, lidar, video, ...
   python3 examples/8_agipix_launch.py --preflight                     # check the paths without starting
   ```
   `agisim` opens the same in tmux, together with QGroundControl. Ctrl+C stops Isaac Sim and PX4 cleanly.

2. In a new terminal, start the autonomy stack inside the agidocker container:
   ```bash
   runagi
   ```
3. Control the drone: follow the instructions in the top right pane of the container's tmux window.

4. Open the UI in [Foxglove](https://app.foxglove.dev/): open a connection to `ws://localhost:8765`.

See [agidocker](https://github.com/SasaKuruppuarachchi/agidocker) to set up the container and the autonomy stack.

### ROS 2 between Isaac Sim and the container
The container and the drone run ROS 2 Humble. Isaac Sim 6.3 dropped Humble, so AgiSIM uses its bundled Jazzy with CycloneDDS,
and the two talk over DDS. `scripts/isaac_ros_env.sh` selects this automatically (Humble on Isaac Sim 6.2 and older).
- Both sides need the same `ROS_DOMAIN_ID` (5) and `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`.
- Isaac Sim's nodes do not show up in `ros2 node list` in the container; topics and services do.
  `scripts/cyclonedds_isaac_jazzy.xml` explains why.
- `ros2 node list` fails with "empty node name"? A ROS daemon still holds old data: run `ros2 daemon stop` in the container.

### Record a flight video
```bash
python3 examples/8_agipix_launch.py --environment FOREST_PINE_HILLS --splat-mode --record-video ~/flight_01   # --video-view close: fast flight
python3 examples/agipix_video_compose.py ~/flight_01 --speed 4      # needs numpy, OpenCV and ffmpeg; writes ~/flight_01/flight.mp4
```

## Citation

If you find Pegasus Simulator useful in your academic work, please cite the paper below. It is also available [here](https://doi.org/10.1109/ICUAS60882.2024.10556959).
```
@INPROCEEDINGS{10556959,
  author={Jacinto, Marcelo and Pinto, João and Patrikar, Jay and Keller, John and Cunha, Rita and Scherer, Sebastian and Pascoal, António},
  booktitle={2024 International Conference on Unmanned Aircraft Systems (ICUAS)}, 
  title={Pegasus Simulator: An Isaac Sim Framework for Multiple Aerial Vehicles Simulation}, 
  year={2024},
  volume={},
  number={},
  pages={917-922},
  keywords={Simulation;Robot sensing systems;Real-time systems;Sensor systems;Sensors;Task analysis},
  doi={10.1109/ICUAS60882.2024.10556959}}
```
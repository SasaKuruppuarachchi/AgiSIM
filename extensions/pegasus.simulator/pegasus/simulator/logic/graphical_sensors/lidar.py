"""
| File: lidar.py
| Author: Marcelo Jacinto (marcelo.jacinto@tecnico.ulisboa.pt)
| License: BSD-3-Clause. Copyright (c) 2024, Marcelo Jacinto. All rights reserved.
| Description: Simulates a lidar attached to the vehicle
"""
__all__ = ["Lidar"]

from pegasus.simulator.logic.state import State
from pegasus.simulator.logic.graphical_sensors import GraphicalSensor

# Imports the python bindings to interact with lidar sensor
import omni.usd
import omni.kit.commands
from pxr import Gf, UsdGeom, Sdf
from omni.usd import get_stage_next_free_path

# Auxiliary scipy and numpy modules
import numpy as np
from scipy.spatial.transform import Rotation

# Import the replicatore core module used for writing graphical data to ROS 2
import omni.replicator.core as rep

class Lidar(GraphicalSensor):

    def __init__(self, lidar_name, config={}):
        """
        Initialize the Lidar class

        The available configurations for the lidar are available in the folder exts/omni.isaac.sensor/data/lidar_configs
        Check also the official documentation:
        https://docs.omniverse.nvidia.com/isaacsim/latest/features/sensors_simulation/isaac_sim_sensors_rtx_based_lidar.html
        """

        # Initialize the Super class "object" attributes
        super().__init__(sensor_type="Lidar", update_rate=config.get("frequency", 60.0)) 

        # Setup the name of the camera primitive path
        self._lidar_name = lidar_name
        self._stage_prim_path = ""

        # Configurations of the Lidar
        self._position = config.get("position", np.array([0.0, 0.0, 0.10]))
        ori_config = config.get("orientation", np.array([0.0, 0.0, 0.0]))
        if len(ori_config) == 3:
            quat = Rotation.from_euler("ZYX", ori_config, degrees=True).as_quat() # [qx, qy, qz, qw]
            self._orientation = np.array([quat[3], quat[0], quat[1], quat[2]]) # [qw, qx, qy, qz]
        elif len(ori_config) == 4:
            self._orientation = np.array(ori_config) # [qw, qx, qy, qz]
        else:
            self._orientation = np.array([1.0, 0.0, 0.0, 0.0])

        self._sensor_configuration = config.get("sensor_configuration", "Example_Rotary")
        self._show_render = config.get("show_render", False)
        self._frame_id = config.get("frame_id", "lidar_link")
        # Isaac Sim 6 propagates auxiliary RTX metadata through this RenderVar.
        # Leave existing profiles alone unless the caller explicitly requests it.
        self._aux_output_level = config.get("aux_output_level", None)
        if self._aux_output_level not in (None, "NONE", "BASIC", "EXTRA", "FULL"):
            raise ValueError("Invalid lidar aux_output_level")

        # Number of 0.1 s scans before the Mid_360_NR pattern repeats (None = profile default).
        self._emitter_states = config.get("emitter_states", None)

        self._sensor = None

    def initialize(self, vehicle):
        """
        Initialize the Lidar sensor
        """
        super().initialize(vehicle)
        
        # Get the complete stage prefix for the lidar
        self._stage_prim_path = get_stage_next_free_path(omni.usd.get_context().get_stage(), self._vehicle.prim_path + "/body/" + self._lidar_name, False)

        # Get the camera name that was actually created (and update the camera name)
        self._lidar_name = self._stage_prim_path.rpartition("/")[-1]
        
        sensor_cfg = (
            self._sensor_configuration
            if isinstance(self._sensor_configuration, str)
            else self._sensor_configuration.get("sensor_configuration", "Example_Rotary")
        )

        if sensor_cfg == "Mid_360_NR":
            # Non-repetitive Mid-360 (Isaac Sim 6.3 or later), authored from the scan model instead of an asset file.
            from pegasus.simulator.logic.graphical_sensors.mid360_profile import DEFAULT_STATES, author_mid360

            self._sensor = author_mid360(
                omni.usd.get_context().get_stage(), self._stage_prim_path, self._emitter_states or DEFAULT_STATES
            )
            xform = UsdGeom.Xformable(self._sensor)
            xform.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in self._position]))
            xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*[float(v) for v in self._orientation]))
        else:
            _, self._sensor = omni.kit.commands.execute(
                "IsaacSensorCreateRtxLidar",
                path=self._lidar_name,
                parent=self._vehicle.prim_path + "/body",
                config=sensor_cfg,
                translation=(self._position[0], self._position[1], self._position[2]),
                orientation=Gf.Quatd(self._orientation[0], self._orientation[1], self._orientation[2], self._orientation[3])
            )
        if self._aux_output_level is not None:
            self._sensor.CreateAttribute(
                "_replicator:rendervar:GenericModelOutput:channels",
                Sdf.ValueTypeNames.StringArray, True,
            ).Set([self._aux_output_level])
    
    def start(self):

        # If show_render is True, then create a render product for the lidar in the Isaac Sim environment
        if self._show_render:
            hydra_texture = rep.create.render_product(self._sensor.GetPath(), [1, 1], name="Isaac")
            writer = rep.writers.get("RtxLidar" + "ROS2PublishPointCloud")
            writer.initialize(topicName="point_cloud", frameId="base_scan")
            writer.attach([hydra_texture])

    @property
    def state(self):
        """
        (dict) The 'state' of the sensor, i.e. the data produced by the sensor at any given point in time
        """
        return self._state
    
    @GraphicalSensor.update_at_rate
    def update(self, state: State, dt: float):
        """Method that gets the data from the lidar and returns it as a dictionary.

        Args:
            state (State): The current state of the vehicle.
            dt (float): The time elapsed between the previous and current function calls (s).

        Returns:
            (dict) A dictionary containing the current state of the sensor (the data produced by the sensor)
        """

        # Return the prim path, name, and frame_id of the lidar
        self._state = {
            "lidar_name": self._lidar_name,
            "stage_prim_path": self._stage_prim_path,
            "frame_id": self._frame_id
        }

        return self._state

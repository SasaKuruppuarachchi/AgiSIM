"""Headless flight video for splat-mode runs (opt-in: 8_agipix.py --splat-mode --record-video DIR).

A world-frame chase camera (agipix_chase_camera motion and settings) is rendered as an RTX
camera at 30 Hz of simulation time, so agile flight plays smoothly at real speed. SplatRecorder
hands over each 10 Hz batch of the four onboard images and the stitched panorama. JPEG encoding
runs on worker threads; the render thread only converts and resizes. Compose the MP4 afterwards
with agipix_video_compose.py.

Output layout: chase/<stamp>.jpg (1280x720, 30 Hz), cams/<CAM>/<stamp>.jpg (640x400, 10 Hz),
pano/<stamp>.jpg (1024x256, 10 Hz), meta.json (settings, written at start) and frames.csv (stamp,
GT position/velocity; one flushed line per chase frame, so it survives a hard kill of Kit).
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import cv2
import numpy as np

from agipix_splat_geometry import MOUNT_SET, MOUNTS, RATE_HZ

VIDEO_WIDTH, VIDEO_HEIGHT = 1280, 720
TILE_SIZE = (640, 400)
JPEG_QUALITY = 92
CHASE_RATE_HZ = 30.0
MAX_PENDING = 96  # Writes in flight before the render thread waits for disk.
# Exposure of the video camera only, in stops: the sky light of FOREST_FI burns out, the upper floor of AKW_2F is dark.
EXPOSURE_STOPS = {"FOREST_FI": -1.0, "AKW_2F": 1.5}


def chase_writer(video):
    """Replicator writer that hands every rendered chase frame to `video` with its simulation time."""
    import omni.replicator.core as rep
    from isaacsim.core.simulation_manager import SimulationManager

    class ChaseWriter(rep.Writer):
        def __init__(self):
            self.version = "1.0.0"
            self.data_structure = "renderProduct"
            self.annotators = [rep.annotators.get("rgb")]
            self._last = 0
            self._time = SimulationManager._simulation_manager_interface
            self.attach([video.render_product])

        def write_metadata(self):
            self._is_metadata_written = True

        def write(self, data):
            try:
                if not SimulationManager.is_simulating():
                    return
                seconds = self._time.get_simulation_time_at_time(tuple(map(int, data["reference_time"])))
                stamp = round(seconds * 1e9) if math.isfinite(seconds) else 0
                image = np.asarray(next(iter(data["renderProducts"].values()))["rgb"]["data"])
                if stamp > self._last and image.size:
                    self._last = stamp
                    video.submit_chase(stamp, image)
            except Exception as error:  # Kit swallows writer exceptions; check_error() raises it in the main loop.
                video.error = error

    return ChaseWriter()


class VideoRecorder:
    PRIM_PATH = "/World/VideoChaseCamera"

    def __init__(self, stage, vehicle_prim_path, simulation_time, settings, output_dir, environment,
                 state_fn=None):
        import omni.replicator.core as rep
        from isaacsim.sensors.experimental.rtx import RtxCamera

        from agipix_chase_camera import ChaseCamera

        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=False)
        for sub in ["chase", "pano"] + [f"cams/{m.name}" for m in MOUNTS]:
            (self.output_dir / sub).mkdir(parents=True)
        self.sensor = RtxCamera(self.PRIM_PATH, tick_rate=CHASE_RATE_HZ)
        self.chase = ChaseCamera(stage, vehicle_prim_path, simulation_time, settings,
                                 prim_path=self.PRIM_PATH, bind_viewport=False)
        from pxr import UsdGeom

        camera = UsdGeom.Camera(stage.GetPrimAtPath(self.PRIM_PATH))
        camera.CreateVerticalApertureAttr(20.955 * VIDEO_HEIGHT / VIDEO_WIDTH)
        if environment in EXPOSURE_STOPS:
            camera.CreateExposureIsoAttr(100.0 * 2.0 ** EXPOSURE_STOPS[environment])  # RTX ignores exposure compensation
        self.render_product = rep.create.render_product(self.PRIM_PATH, (VIDEO_WIDTH, VIDEO_HEIGHT),
                                                        name="Video_Chase")
        self._state_fn = state_fn
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="agipix_video")
        self._pending = deque()
        self._closed = False
        self.error = None
        self._meta = dict(environment=environment, mount_set=MOUNT_SET, rate_hz=RATE_HZ, chase_rate_hz=CHASE_RATE_HZ,
                          chase=dict(vars(settings)) if settings is not None else None,
                          mounts={m.name: dict(position_m=list(m.position), yaw_deg=m.yaw_degrees,
                                               pitch_deg=m.pitch_degrees) for m in MOUNTS})
        (self.output_dir / "meta.json").write_text(json.dumps(self._meta, indent=1))
        self._csv = open(self.output_dir / "frames.csv", "w", buffering=1)
        self._csv.write("stamp_ns,x,y,z,vx,vy,vz\n")
        self._chase_writer = chase_writer(self)
        print("AGIPIX_VIDEO_OUTPUT=" + str(self.output_dir), flush=True)

    def update(self, position, simulation_time):
        self.chase.update(position, simulation_time)

    def submit(self, stamp, images, panorama):
        """Called from SplatRecorder.write() with one synchronized 10 Hz batch of the onboard cameras."""
        if self._closed:
            return
        self.check_error()
        jobs = [(self.output_dir / "cams" / name / f"{int(stamp):019d}.jpg",
                 cv2.cvtColor(cv2.resize(image, TILE_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
                for name, image in images.items()]
        jobs.append((self.output_dir / "pano" / f"{int(stamp):019d}.jpg", cv2.cvtColor(panorama, cv2.COLOR_RGB2BGR)))
        self._submit(jobs)

    def submit_chase(self, stamp, rgba):
        """Called from the chase writer with every 30 Hz frame."""
        if self._closed:
            return
        values = ["", "", "", "", "", ""]
        if self._state_fn is not None:
            position, velocity = self._state_fn()
            values = [f"{v:.4f}" for v in (*np.asarray(position, float), *np.asarray(velocity, float))]
        self._csv.write(",".join([str(int(stamp))] + values) + "\n")
        self._submit([(self.output_dir / "chase" / f"{int(stamp):019d}.jpg",
                       cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2BGR))])

    def _submit(self, jobs):
        while len(self._pending) >= MAX_PENDING:
            self._pending.popleft().result()
        self._pending.append(self._pool.submit(self._write, jobs))

    @staticmethod
    def _write(jobs):
        for path, image in jobs:
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                raise OSError(f"Could not write {path}")

    def check_error(self):
        if self.error is not None:
            raise RuntimeError("Video capture failed") from self.error
        while self._pending and self._pending[0].done():
            self._pending.popleft().result()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._chase_writer.detach()
            while self._pending:
                self._pending.popleft().result()
        finally:
            self._pool.shutdown(wait=True)
            self._csv.close()

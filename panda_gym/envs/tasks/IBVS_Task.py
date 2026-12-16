import math
import os
import struct
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import pybullet
from transforms3d.quaternions import mat2quat

import panda_gym.assets
from panda_gym.envs.core import Task
from panda_gym.pybullet import PyBullet
from panda_gym.utils import *


class IBVS_Class_v3(Task):
    """IBVS task with selectable target object and 64x64 image observations."""

    def __init__(
        self,
        sim: PyBullet,
        reward_type: str = "sparse",
        pixel_dist_threshold: float = 3.0,
        target_type: str = "toy_horse",
    ) -> None:

        super().__init__(sim)

        self.task_name = "IBVS_Class_v3"
        self.reward_type = reward_type
        self.pixel_dist_threshold = pixel_dist_threshold

        self.target_type = self._normalize_target_type(target_type)
        self.uses_image_observation = True

        self.arm_id = self.sim._bodies_idx["panda"]
        self.physics_client = self.sim.physics_client

        self.terminated_flag = False
        self.out_of_fov_flag = False

        # RealSense D435i aligned RGB style render: 640x480 -> center crop 480x480 -> resize 64x64.
        self.raw_image_width = 640
        self.raw_image_height = 480
        self.crop_size = min(self.raw_image_width, self.raw_image_height)
        self.crop_x0 = (self.raw_image_width - self.crop_size) // 2
        self.crop_y0 = (self.raw_image_height - self.crop_size) // 2
        self.image_width = 64
        self.image_height = 64
        self.image_size = self.image_width
        self.display_scale = 8

        # Approximate D435i aligned RGB intrinsics at 640x480.
        self.raw_fx = 615.0
        self.raw_fy = 615.0
        self.raw_cx = self.raw_image_width / 2.0
        self.raw_cy = self.raw_image_height / 2.0

        self.resize_scale_x = self.image_width / self.crop_size
        self.resize_scale_y = self.image_height / self.crop_size
        self.fx = self.raw_fx * self.resize_scale_x
        self.fy = self.raw_fy * self.resize_scale_y
        self.cx = (self.raw_cx - self.crop_x0) * self.resize_scale_x
        self.cy = (self.raw_cy - self.crop_y0) * self.resize_scale_y
        self.f_pixel = self.fx

        self.camera_matrix = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        self.raw_camera_matrix = np.array(
            [[self.raw_fx, 0.0, self.raw_cx], [0.0, self.raw_fy, self.raw_cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        self.dist_coeffs = np.zeros(5, dtype=np.float32)

        self.camera_params = {
            "fov": self._compute_vertical_fov(self.raw_fy, self.raw_image_height),
            "nearVal": 0.05,
            "farVal": 10.0,
            "image_width": self.raw_image_width,
            "image_height": self.raw_image_height,
        }

        self.image_diagonal = np.sqrt(self.image_width**2 + self.image_height**2)
        # Bound reward-side distances so a feature point that is behind the
        # camera, too close, or far outside the image cannot produce a huge
        # negative reward in a single step.
        self.max_feature_distance = 1.5 * self.image_diagonal
        # A smaller scale makes the shaped-reward gradient visible near the
        # goal (previously 1 / image_diagonal ~= 0.011 per pixel).
        self.dense_reward_scale = 30.0
        # Linearly ramp the success bonus between the success threshold and
        # this distance instead of applying a +1 cliff at the threshold.
        self.success_bonus_ramp_pixels = 10.0
        self.dense_success_bonus = 1.0
        self.software_render_background = 236

        self.goal_marker_depth = 0.32
        self.tag_family = cv2.aruco.DICT_APRILTAG_36h11
        self.tag_id = 0
        self.marker_size = 0.14
        self.marker_thickness = 0.001
        self.apriltag_marker_pixels = 384
        self.apriltag_border_pixels = 64
        self.apriltag_texture_size = self.apriltag_marker_pixels + 2 * self.apriltag_border_pixels
        self.apriltag_detectable_ratio = self.apriltag_marker_pixels / float(self.apriltag_texture_size)
        self.toy_horse_length = 0.14
        self.toy_horse_rgba = (0.03, 0.025, 0.02, 1.0)
        self.toy_horse_specular = (0.15, 0.15, 0.15)
        self.drawer_unified_scale = 0.737
        self.drawer_body_rgba = (0.38, 0.267, 0.235, 1.0)
        self.drawer_handle_rgba = (0.0, 0.0, 0.0, 1.0)
        self.marker_zero_pt_pos = [0.0, 0.0, 0.0]
        self.marker_zero_pt_ori = [0.0, 0.0, 0.0, 1.0]
        self.marker_plane_pts2marker_zero_pt = None
        self.features_pts2marker_zero_pt = None
        self.extra_target_body_ids = []
        self._configure_target_geometry()
        self.num_feature_points = int(self.features_pts2marker_zero_pt.shape[1])

        self.min_visible_edge_pixels = 6.0
        if self.target_type == "drawer":
            self.marker_pos_range = [
                [self.drawer_base_position[0] - self.drawer_xyz_half_range, self.drawer_base_position[0] + self.drawer_xyz_half_range],
                [self.drawer_base_position[1] - self.drawer_xyz_half_range, self.drawer_base_position[1] + self.drawer_xyz_half_range],
                [self.drawer_base_position[2]- self.drawer_xyz_half_range, self.drawer_base_position[2]+ self.drawer_xyz_half_range],
            ]
            self.rpy_angle_range = [0.0, 0.0, self.drawer_yaw_range]
        else:
            self.marker_pos_range = [[-0.30, 0.00], [-0.22, 0.22], [self.marker_zero_pt_pos[2], self.marker_zero_pt_pos[2]]]
            self.rpy_angle_range = [0.0, 0.0, np.pi / 2.0]
        self.missing_feature_penalty_scale = 1.0
        self.invalid_point_fill_value = np.array(
            [-float(self.image_width), -float(self.image_height)],
            dtype=np.float32,
        )

        self._apriltag_dict = cv2.aruco.getPredefinedDictionary(self.tag_family)
        self._apriltag_detector = cv2.aruco.ArucoDetector(
            self._apriltag_dict, cv2.aruco.DetectorParameters()
        )
        self.apriltag_texture_name = self._ensure_apriltag_texture() if self.target_type == "apriltag" else ""
        self.camera_renderer = self.physics_client.ER_BULLET_HARDWARE_OPENGL
        self.feature_point_debug_ids = []
        self.target_frame_debug_ids = {"x": -1, "y": -1, "z": -1, "text": -1}

        self.marker_zero_pt: Optional[int] = None
        self.step = 0

        with self.sim.no_rendering():
            self._create_scene()
        self.goal_image = self._build_goal_image()
        self.goal = self._sample_goal()

    def _compute_vertical_fov(self, fy: float, image_height: int) -> float:
        return float(np.degrees(2.0 * np.arctan(image_height / (2.0 * fy))))

    def _normalize_target_type(self, target_type: str) -> str:
        normalized = target_type.strip().lower().replace("-", "_")
        aliases = {
            "tag": "apriltag",
            "april_tag": "apriltag",
            "apriltag": "apriltag",
            "horse": "toy_horse",
            "toyhorse": "toy_horse",
            "toy_horse": "toy_horse",
            "drawer": "drawer",
        }
        if normalized not in aliases:
            raise ValueError("target_type must be one of {'apriltag', 'toy_horse', 'drawer'}")
        return aliases[normalized]

    def _configure_target_geometry(self) -> None:
        if self.target_type == "apriltag":
            self.marker_zero_pt_pos = [0.0, 0.0, 0.001]
            self.marker_zero_pt_ori = [0.0, 0.0, 0.0, 1.0]
            self.marker_plane_pts2marker_zero_pt = self._build_plane_corners()
            self.features_pts2marker_zero_pt = self._build_tag_corners()
            return

        if self.target_type == "drawer":
            self._configure_drawer_geometry()
            return

        self._configure_toy_horse_geometry()

    def _configure_toy_horse_geometry(self) -> None:
        self.marker_zero_pt_pos = [0.0, 0.0, 0.0]
        self.marker_zero_pt_ori = [0.0, 0.0, 0.0, 1.0]
        self.marker_plane_pts2marker_zero_pt = np.zeros((4, 4), dtype=np.float32)
        self.toy_horse_mesh_path = self._resolve_toy_horse_mesh_path()
        mins, maxs, has_face_color = self._read_binary_stl_bounds(self.toy_horse_mesh_path)
        self.toy_horse_mesh_triangles = self._read_binary_stl_triangles(self.toy_horse_mesh_path)
        self.toy_horse_mesh_mins = np.asarray(mins, dtype=np.float32)
        self.toy_horse_mesh_maxs = np.asarray(maxs, dtype=np.float32)
        self.toy_horse_has_face_color = has_face_color
        self.toy_horse_mesh_extents = self.toy_horse_mesh_maxs - self.toy_horse_mesh_mins
        longest_side = float(np.max(self.toy_horse_mesh_extents))
        if longest_side <= 0.0:
            raise ValueError(f"Degenerate mesh extents for {self.toy_horse_mesh_path}")
        self.toy_horse_scale = self.toy_horse_length / longest_side
        self.toy_horse_lie_euler = [0.0, np.pi / 2.0, 0.0]
        self.toy_horse_lie_rotation = Ry(np.pi / 2.0).astype(np.float32)
        self.toy_horse_lie_orientation = self.physics_client.getQuaternionFromEuler(self.toy_horse_lie_euler)
        self.toy_horse_visual_offset = self._compute_toy_horse_visual_offset()
        self.toy_horse_triangles_in_target = self._build_toy_horse_triangles_in_target()
        self.features_pts2marker_zero_pt = self._build_toy_horse_feature_points()

    def _configure_drawer_geometry(self) -> None:
        self.marker_zero_pt_pos = [0.0, 0.0, 0.0]
        self.marker_zero_pt_ori = [0.0, 0.0, 0.0, 1.0]
        self.marker_plane_pts2marker_zero_pt = np.zeros((4, 4), dtype=np.float32)
        self.drawer_body_mesh_path = self._resolve_mesh_path("drawer_without_handle.stl")
        self.drawer_handle_mesh_path = self._resolve_mesh_path("drawer_handle.stl")

        body_mins, body_maxs, body_has_face_color = self._read_binary_stl_bounds(self.drawer_body_mesh_path)
        handle_mins, handle_maxs, handle_has_face_color = self._read_binary_stl_bounds(self.drawer_handle_mesh_path)
        self.drawer_body_mesh_triangles = self._read_binary_stl_triangles(self.drawer_body_mesh_path)
        self.drawer_handle_mesh_triangles = self._read_binary_stl_triangles(self.drawer_handle_mesh_path)

        self.drawer_body_has_face_color = body_has_face_color
        self.drawer_handle_has_face_color = handle_has_face_color
        self.drawer_body_mins = np.asarray(body_mins, dtype=np.float32) * self.drawer_unified_scale
        self.drawer_body_maxs = np.asarray(body_maxs, dtype=np.float32) * self.drawer_unified_scale
        self.drawer_handle_mins = np.asarray(handle_mins, dtype=np.float32) * self.drawer_unified_scale
        self.drawer_handle_maxs = np.asarray(handle_maxs, dtype=np.float32) * self.drawer_unified_scale
        self.drawer_body_triangles_in_target = self._build_scaled_triangles_in_target(
            self.drawer_body_mesh_triangles,
            self.drawer_unified_scale,
        )
        self.drawer_handle_triangles_in_target = self._build_scaled_triangles_in_target(
            self.drawer_handle_mesh_triangles,
            self.drawer_unified_scale,
        )

        self.drawer_base_yaw = -np.pi / 2.0
        self.drawer_world_euler = [0.0, 0.0, self.drawer_base_yaw]
        self.drawer_world_orientation = self.physics_client.getQuaternionFromEuler(self.drawer_world_euler)
        # self.drawer_base_position = [0.4, -0.1, 0.3]
        self.drawer_base_position = [0.4, 0.0, 0.3]
        self.drawer_xyz_half_range = 0.1
        self.drawer_yaw_range = 0.2

        # self.drawer_xyz_half_range = 0.
        # self.drawer_yaw_range = 0.

        self.drawer_reset_ik_seed_angles = np.array(
            [0.068, -1.02, -0.076, -2.119, 0.023, 2.666, 0.7, 0.0, 0.0],
            dtype=np.float32,
        )



        self.drawer_front_y = float(min(self.drawer_body_mins[1], self.drawer_handle_mins[1]))
        self.drawer_camera_base_rotation_in_target = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float32,
        )
        self.drawer_reset_face_distance = 1.0
        self.drawer_reset_camera_height = 0.6
        self.drawer_reset_end_effector_yaw = 0.0
        self.drawer_goal_face_distance = 0.71
        self.drawer_goal_camera_height = 0.52
        self.drawer_goal_end_effector_yaw = 0.0
        self.drawer_reset_camera_position_in_target = self._build_drawer_camera_position_in_target(
            face_distance=self.drawer_reset_face_distance,
            camera_height=self.drawer_reset_camera_height,
        )
        self.drawer_goal_camera_position_in_target = self._build_drawer_camera_position_in_target(
            face_distance=self.drawer_goal_face_distance,
            camera_height=self.drawer_goal_camera_height,
        )
        self.drawer_camera_rotation_in_target = self._build_drawer_camera_rotation_in_target(
            self.drawer_goal_end_effector_yaw
        )
        self.drawer_goal_target2camera = self._camera_pose_in_target_to_target2camera(
            self.drawer_goal_camera_position_in_target,
            self.drawer_camera_rotation_in_target,
        )
        self.features_pts2marker_zero_pt = self._build_drawer_feature_points()

    def _resolve_toy_horse_mesh_path(self) -> Path:
        return self._resolve_mesh_path("toy-horse.stl")

    def _resolve_mesh_path(self, mesh_name: str) -> Path:
        repo_root = Path(__file__).resolve().parents[3]
        candidates = [
            repo_root / "scripts" / mesh_name,
            Path(panda_gym.assets.get_data_path()) / mesh_name,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Could not find {mesh_name} in ./scripts or panda_gym/assets")

    def _read_binary_stl_bounds(self, mesh_path: Path) -> Tuple[list, list, bool]:
        with mesh_path.open("rb") as handle:
            header = handle.read(80)
            if len(header) != 80:
                raise ValueError(f"Invalid STL header: {mesh_path}")

            triangle_count_raw = handle.read(4)
            if len(triangle_count_raw) != 4:
                raise ValueError(f"Invalid STL triangle count: {mesh_path}")
            triangle_count = struct.unpack("<I", triangle_count_raw)[0]

            mins = [math.inf, math.inf, math.inf]
            maxs = [-math.inf, -math.inf, -math.inf]
            has_face_color = False

            for _ in range(triangle_count):
                if len(handle.read(12)) != 12:
                    raise ValueError(f"Unexpected EOF while reading normals: {mesh_path}")

                for _ in range(3):
                    vertex_raw = handle.read(12)
                    if len(vertex_raw) != 12:
                        raise ValueError(f"Unexpected EOF while reading vertices: {mesh_path}")
                    vertex = struct.unpack("<fff", vertex_raw)
                    for idx, value in enumerate(vertex):
                        mins[idx] = min(mins[idx], value)
                        maxs[idx] = max(maxs[idx], value)

                attr_raw = handle.read(2)
                if len(attr_raw) != 2:
                    raise ValueError(f"Unexpected EOF while reading attribute bytes: {mesh_path}")
                has_face_color = has_face_color or struct.unpack("<H", attr_raw)[0] != 0

        return mins, maxs, has_face_color

    def _read_binary_stl_triangles(self, mesh_path: Path) -> np.ndarray:
        with mesh_path.open("rb") as handle:
            header = handle.read(80)
            if len(header) != 80:
                raise ValueError(f"Invalid STL header: {mesh_path}")

            triangle_count_raw = handle.read(4)
            if len(triangle_count_raw) != 4:
                raise ValueError(f"Invalid STL triangle count: {mesh_path}")
            triangle_count = struct.unpack("<I", triangle_count_raw)[0]
            triangles = np.empty((triangle_count, 3, 3), dtype=np.float32)

            for tri_idx in range(triangle_count):
                if len(handle.read(12)) != 12:
                    raise ValueError(f"Unexpected EOF while reading normals: {mesh_path}")

                for vertex_idx in range(3):
                    vertex_raw = handle.read(12)
                    if len(vertex_raw) != 12:
                        raise ValueError(f"Unexpected EOF while reading vertices: {mesh_path}")
                    triangles[tri_idx, vertex_idx] = struct.unpack("<fff", vertex_raw)

                if len(handle.read(2)) != 2:
                    raise ValueError(f"Unexpected EOF while reading attribute bytes: {mesh_path}")

        return triangles

    def _compute_toy_horse_visual_offset(self) -> np.ndarray:
        xs = [self.toy_horse_mesh_mins[0], self.toy_horse_mesh_maxs[0]]
        ys = [self.toy_horse_mesh_mins[1], self.toy_horse_mesh_maxs[1]]
        zs = [self.toy_horse_mesh_mins[2], self.toy_horse_mesh_maxs[2]]
        corners = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float32)
        transformed = (self.toy_horse_lie_rotation @ (corners * self.toy_horse_scale).T).T
        local_min = transformed.min(axis=0)
        local_max = transformed.max(axis=0)
        return np.array(
            [
                -0.5 * (local_min[0] + local_max[0]),
                -0.5 * (local_min[1] + local_max[1]),
                -local_min[2],
            ],
            dtype=np.float32,
        )

    def _build_toy_horse_triangles_in_target(self) -> np.ndarray:
        triangles = self.toy_horse_mesh_triangles.reshape(-1, 3).astype(np.float32)
        transformed = (
            self.toy_horse_lie_rotation @ (triangles * self.toy_horse_scale).T
        ).T + self.toy_horse_visual_offset
        return transformed.reshape(-1, 3, 3)

    def _build_scaled_triangles_in_target(self, triangles: np.ndarray, scale: float) -> np.ndarray:
        return (triangles.reshape(-1, 3, 3).astype(np.float32) * float(scale)).astype(np.float32)

    def _camera_pose_in_target_to_target2camera(
        self,
        camera_position_in_target: np.ndarray,
        camera_rotation_in_target_from_camera: np.ndarray,
    ) -> np.ndarray:
        T_camera2target = np.eye(4, dtype=np.float32)
        T_camera2target[:3, :3] = np.asarray(camera_rotation_in_target_from_camera, dtype=np.float32)
        T_camera2target[:3, 3] = np.asarray(camera_position_in_target, dtype=np.float32)
        return get_inv_T_fromT(T_camera2target).astype(np.float32)

    def _build_drawer_camera_position_in_target(
        self,
        face_distance: float,
        camera_height: float,
    ) -> np.ndarray:
        return np.array([0.0, self.drawer_front_y - float(face_distance), float(camera_height)], dtype=np.float32)

    def _build_drawer_camera_rotation_in_target(self, end_effector_yaw: float) -> np.ndarray:
        return (self.drawer_camera_base_rotation_in_target @ Rz(float(end_effector_yaw))).astype(np.float32)

    def _build_drawer_feature_points(self) -> np.ndarray:

        target_points = np.array(
            [
                [ 0.07313246, -0.17869158,0.5],  # old-3: right side of top handle
                [-0.05, -0.17869158,0.5],  # old-4: left side of top handle

                [-0.155, -0.17111938,0.575],  # old-5: upper-left face point
            ],
            dtype=np.float32,
        )

        return np.vstack([target_points.T, np.ones((1, target_points.shape[0]), dtype=np.float32)])

    def _build_toy_horse_feature_points(self) -> np.ndarray:
        # 这里的 4 个点直接定义在 PyBullet 里的 toy_horse 目标坐标系下。
        # 需要微调特征点时，直接改 target_points 里每一行的 [x, y, z] 即可。
        target_points = np.array(
            [
                [0.016, 0.05, 0.03],    # 1: tail/butt connection
                [0.03979298, -0.0588, 0.05880005],   # 2: right eye
                [-0.055, -0.023, 0.04],  # 3: right front hoof
                [-0.055, 0.04, 0.04],   # 4: right rear hoof
            ],
            dtype=np.float32,
        )
        return np.vstack([target_points.T, np.ones((1, target_points.shape[0]), dtype=np.float32)])

    def _matrix_to_pybullet_quaternion(self, rotation: np.ndarray) -> Tuple[float, float, float, float]:
        quat_wxyz = mat2quat(rotation)
        return (
            float(quat_wxyz[1]),
            float(quat_wxyz[2]),
            float(quat_wxyz[3]),
            float(quat_wxyz[0]),
        )

    def _build_plane_corners(self) -> np.ndarray:
        half = self.marker_size / 2.0
        z = 0.0
        return np.array(
            [
                [half, half, z, 1.0],
                [half, -half, z, 1.0],
                [-half, -half, z, 1.0],
                [-half, half, z, 1.0],
            ],
            dtype=np.float32,
        ).T

    def _build_tag_corners(self) -> np.ndarray:
        half = self.marker_size * self.apriltag_detectable_ratio / 2.0
        z = 0.0
        # Marker-frame corner order is chosen so the canonical goal projection
        # lands in image order: right-down -> right-up -> left-up -> left-down.
        return np.array(
            [
                [half, half, z, 1.0],
                [half, -half, z, 1.0],
                [-half, -half, z, 1.0],
                [-half, half, z, 1.0],
            ],
            dtype=np.float32,
        ).T

    def _ensure_apriltag_texture(self) -> str:
        texture_path = Path(panda_gym.assets.get_data_path()) / f"apriltag_36h11_id{self.tag_id}.png"
        if texture_path.exists():
            texture_bgr = cv2.imread(str(texture_path), cv2.IMREAD_COLOR)
            if texture_bgr is None:
                raise RuntimeError(f"Failed to load AprilTag texture from {texture_path}")
            self.apriltag_rgb_image = cv2.cvtColor(texture_bgr, cv2.COLOR_BGR2RGB)
            return texture_path.name

        marker_pixels = self.apriltag_marker_pixels
        border = self.apriltag_border_pixels
        canvas_size = self.apriltag_texture_size
        texture = np.full((canvas_size, canvas_size), 255, dtype=np.uint8)
        marker = np.zeros((marker_pixels, marker_pixels), dtype=np.uint8)
        cv2.aruco.generateImageMarker(self._apriltag_dict, self.tag_id, marker_pixels, marker, 1)
        texture[border:-border, border:-border] = marker
        texture = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
        self.apriltag_rgb_image = cv2.cvtColor(texture, cv2.COLOR_BGR2RGB)
        if not cv2.imwrite(str(texture_path), texture):
            raise RuntimeError(f"Failed to write AprilTag texture to {texture_path}")
        return texture_path.name

    def _create_scene(self) -> None:
        self.sim.create_plane(z_offset=-0.4)
        self.sim.create_table(length=2, width=1.4, height=0.4, x_offset=-0.3)
        if self.target_type == "drawer":
            self._create_drawer_target()
            return
        if self.target_type == "toy_horse":
            self._create_toy_horse_target()
            return

        tag_urdf_path = os.path.join(panda_gym.assets.get_data_path(), "apriltag_plane.urdf")
        self.sim.loadURDF(
            body_name="apriltag_marker",
            fileName=tag_urdf_path,
            basePosition=self.marker_zero_pt_pos,
            baseOrientation=self.marker_zero_pt_ori,
            useFixedBase=True,
        )
        self.marker_zero_pt = self.sim._bodies_idx["apriltag_marker"]

    def _create_toy_horse_target(self) -> None:
        visual_shape_id = self.physics_client.createVisualShape(
            shapeType=self.physics_client.GEOM_MESH,
            fileName=str(self.toy_horse_mesh_path),
            meshScale=[self.toy_horse_scale, self.toy_horse_scale, self.toy_horse_scale],
            visualFramePosition=self.toy_horse_visual_offset.tolist(),
            visualFrameOrientation=self.toy_horse_lie_orientation,
        )
        collision_shape_id = self.physics_client.createCollisionShape(
            shapeType=self.physics_client.GEOM_MESH,
            fileName=str(self.toy_horse_mesh_path),
            meshScale=[self.toy_horse_scale, self.toy_horse_scale, self.toy_horse_scale],
            flags=self.physics_client.GEOM_FORCE_CONCAVE_TRIMESH,
            collisionFramePosition=self.toy_horse_visual_offset.tolist(),
            collisionFrameOrientation=self.toy_horse_lie_orientation,
        )
        self.marker_zero_pt = self.physics_client.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision_shape_id,
            baseVisualShapeIndex=visual_shape_id,
            basePosition=self.marker_zero_pt_pos,
            baseOrientation=self.marker_zero_pt_ori,
        )
        self.sim._bodies_idx["toy_horse_marker"] = self.marker_zero_pt
        if not self.toy_horse_has_face_color:
            self.physics_client.changeVisualShape(
                self.marker_zero_pt,
                -1,
                rgbaColor=self.toy_horse_rgba,
                specularColor=self.toy_horse_specular,
            )

    def _create_drawer_target(self) -> None:
        body_visual_shape_id = self.physics_client.createVisualShape(
            shapeType=self.physics_client.GEOM_MESH,
            fileName=str(self.drawer_body_mesh_path),
            meshScale=[self.drawer_unified_scale, self.drawer_unified_scale, self.drawer_unified_scale],
        )
        body_collision_shape_id = self.physics_client.createCollisionShape(
            shapeType=self.physics_client.GEOM_MESH,
            fileName=str(self.drawer_body_mesh_path),
            meshScale=[self.drawer_unified_scale, self.drawer_unified_scale, self.drawer_unified_scale],
            flags=self.physics_client.GEOM_FORCE_CONCAVE_TRIMESH,
        )
        self.marker_zero_pt = self.physics_client.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=body_collision_shape_id,
            baseVisualShapeIndex=body_visual_shape_id,
            basePosition=self.marker_zero_pt_pos,
            baseOrientation=self.marker_zero_pt_ori,
        )
        self.sim._bodies_idx["drawer_marker"] = self.marker_zero_pt
        if not self.drawer_body_has_face_color:
            self.physics_client.changeVisualShape(
                self.marker_zero_pt,
                -1,
                rgbaColor=self.drawer_body_rgba,
                specularColor=[0.3, 0.3, 0.3],
            )

        handle_visual_shape_id = self.physics_client.createVisualShape(
            shapeType=self.physics_client.GEOM_MESH,
            fileName=str(self.drawer_handle_mesh_path),
            meshScale=[self.drawer_unified_scale, self.drawer_unified_scale, self.drawer_unified_scale],
        )
        handle_body_id = self.physics_client.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=handle_visual_shape_id,
            basePosition=self.marker_zero_pt_pos,
            baseOrientation=self.marker_zero_pt_ori,
        )
        self.extra_target_body_ids = [handle_body_id]
        if not self.drawer_handle_has_face_color:
            self.physics_client.changeVisualShape(
                handle_body_id,
                -1,
                rgbaColor=self.drawer_handle_rgba,
                specularColor=[0.3, 0.3, 0.3],
            )

    def _project_points(self, points2camera: np.ndarray) -> np.ndarray:
        pts = []
        for i in range(points2camera.shape[1]):
            x, y, z = points2camera[:, i]
            if z <= 1e-6:
                pts.append((np.nan, np.nan))
                continue
            u = x / z * self.fx + self.cx
            v = y / z * self.fy + self.cy
            pts.append((u, v))
        return np.array(pts, dtype=np.float32)

    def _project_points_raw(self, points2camera: np.ndarray) -> np.ndarray:
        pts = []
        for i in range(points2camera.shape[1]):
            x, y, z = points2camera[:, i]
            if z <= 1e-6:
                pts.append((np.nan, np.nan))
                continue
            u = x / z * self.raw_fx + self.raw_cx
            v = y / z * self.raw_fy + self.raw_cy
            pts.append((u, v))
        return np.array(pts, dtype=np.float32)

    def _mean_edge_length(self, pts: np.ndarray) -> float:
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
            return 0.0
        edges = []
        for idx in range(pts.shape[0]):
            a = pts[idx]
            b = pts[(idx + 1) % pts.shape[0]]
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                return 0.0
            edges.append(np.linalg.norm(a - b))
        return float(np.mean(edges))

    def _center_crop_rgb(self, rgb_img: np.ndarray) -> np.ndarray:
        return rgb_img[
            self.crop_y0 : self.crop_y0 + self.crop_size,
            self.crop_x0 : self.crop_x0 + self.crop_size,
            :,
        ]

    def _resize_crop_to_model_input(self, cropped_rgb: np.ndarray) -> np.ndarray:
        resized = cv2.resize(
            cropped_rgb,
            (self.image_width, self.image_height),
            interpolation=cv2.INTER_NEAREST,
        )
        return resized.astype(np.uint8)

    def _rgb_to_gray_image(
        self,
        image: np.ndarray,
        binarize: bool = True,
        threshold: int = 50,
    ) -> np.ndarray:
        if image.ndim == 2:
            gray = image.astype(np.uint8)
        elif image.ndim == 3 and image.shape[-1] == 1:
            gray = image[:, :, 0].astype(np.uint8)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.uint8)
        if binarize:
            _, gray = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        return gray[:, :, None].astype(np.uint8)

    def _gray_to_canny_image(
        self,
        image: np.ndarray,
        threshold1: int = 100,
        threshold2: int = 200,
    ) -> np.ndarray:
        if image.ndim == 3 and image.shape[-1] == 1:
            gray = image[:, :, 0].astype(np.uint8)
        else:
            gray = np.asarray(image, dtype=np.uint8)
        edges = cv2.Canny(gray, threshold1=threshold1, threshold2=threshold2)
        return edges[:, :, None].astype(np.uint8)





    def _compose_tag_on_raw_image(self, raw_rgb: np.ndarray, raw_pts: np.ndarray) -> np.ndarray:
        if raw_pts.shape != (4, 2) or not np.isfinite(raw_pts).all():
            return raw_rgb

        src_h, src_w = self.apriltag_rgb_image.shape[:2]
        src_corners = np.array(
            [[0, 0], [src_w - 1, 0], [src_w - 1, src_h - 1], [0, src_h - 1]],
            dtype=np.float32,
        )
        homography = cv2.getPerspectiveTransform(src_corners, raw_pts.astype(np.float32))
        warped_tag = cv2.warpPerspective(
            self.apriltag_rgb_image,
            homography,
            (self.raw_image_width, self.raw_image_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        warped_mask = cv2.warpPerspective(
            np.full((src_h, src_w), 255, dtype=np.uint8),
            homography,
            (self.raw_image_width, self.raw_image_height),
            flags=cv2.INTER_LINEAR,
        )
        warped_mask = warped_mask[..., None].astype(np.float32) / 255.0
        composed = (
            warped_mask * warped_tag.astype(np.float32)
            + (1.0 - warped_mask) * raw_rgb.astype(np.float32)
        )
        return np.clip(composed, 0, 255).astype(np.uint8)

    def _render_apriltag_overlay(self, raw_rgb: np.ndarray) -> np.ndarray:
        plane_points2camera = self.getT_marker_zero_pt2camera() @ self.marker_plane_pts2marker_zero_pt
        raw_pts = self._project_points_raw(plane_points2camera[:3, :])
        return self._compose_tag_on_raw_image(raw_rgb, raw_pts)

    def _render_triangles_on_raw_image(
        self,
        raw_rgb: np.ndarray,
        target2camera: np.ndarray,
        triangles_in_target: np.ndarray,
        color: Tuple[int, int, int],
    ) -> np.ndarray:
        triangles = triangles_in_target.reshape(-1, 3).T
        triangles2camera = (target2camera[:3, :3] @ triangles) + target2camera[:3, 3:4]
        triangles2camera = triangles2camera.T.reshape(-1, 3, 3)
        valid_mask = np.all(triangles2camera[:, :, 2] > 1e-6, axis=1)
        valid_triangles = triangles2camera[valid_mask]
        if valid_triangles.size == 0:
            return raw_rgb

        projected = np.empty((valid_triangles.shape[0], 3, 2), dtype=np.float32)
        projected[:, :, 0] = valid_triangles[:, :, 0] / valid_triangles[:, :, 2] * self.raw_fx + self.raw_cx
        projected[:, :, 1] = valid_triangles[:, :, 1] / valid_triangles[:, :, 2] * self.raw_fy + self.raw_cy
        depth_order = np.argsort(np.mean(valid_triangles[:, :, 2], axis=1))[::-1]
        for tri_idx in depth_order:
            tri = np.round(projected[tri_idx]).astype(np.int32)
            cv2.fillConvexPoly(raw_rgb, tri, color=color, lineType=cv2.LINE_AA)
        return raw_rgb

    def _render_toy_horse_raw_rgb(self, target2camera: np.ndarray) -> np.ndarray:
        raw_rgb = np.full(
            (self.raw_image_height, self.raw_image_width, 3),
            self.software_render_background,
            dtype=np.uint8,
        )
        return self._render_triangles_on_raw_image(raw_rgb, target2camera, self.toy_horse_triangles_in_target, (0, 0, 0))

    def _render_drawer_raw_rgb(self, target2camera: np.ndarray) -> np.ndarray:
        raw_rgb = np.full(
            (self.raw_image_height, self.raw_image_width, 3),
            self.software_render_background,
            dtype=np.uint8,
        )
        raw_rgb = self._render_triangles_on_raw_image(
            raw_rgb,
            target2camera,
            self.drawer_body_triangles_in_target,
            tuple(int(round(v * 255.0)) for v in self.drawer_body_rgba[:3]),
        )
        raw_rgb = self._render_triangles_on_raw_image(
            raw_rgb,
            target2camera,
            self.drawer_handle_triangles_in_target,
            tuple(int(round(v * 255.0)) for v in self.drawer_handle_rgba[:3]),
        )
        return raw_rgb

    def _get_goal_target2camera(self) -> np.ndarray:
        if self.target_type == "drawer":
            return self.drawer_goal_target2camera.copy()
        T_marker2camera = np.eye(4, dtype=np.float32)
        T_marker2camera[:3, 3] = np.array([0.0, 0.0, self.goal_marker_depth], dtype=np.float32)
        return T_marker2camera

    def _build_goal_image(self) -> np.ndarray:
        if self.target_type == "toy_horse":
            return self._build_rendered_goal_image()
        if self.target_type == "drawer":
            return self._build_drawer_goal_image()

        goal_raw_rgb = np.full(
            (self.raw_image_height, self.raw_image_width, 3),
            236,
            dtype=np.uint8,
        )
        desired_T_marker2camera = np.eye(4, dtype=np.float32)
        desired_T_marker2camera[:3, 3] = np.array([0.0, 0.0, self.goal_marker_depth], dtype=np.float32)
        desired_plane2camera = desired_T_marker2camera @ self.marker_plane_pts2marker_zero_pt
        raw_pts = self._project_points_raw(desired_plane2camera[:3, :])
        goal_raw_rgb = self._compose_tag_on_raw_image(goal_raw_rgb, raw_pts)
        goal_crop_rgb = self._center_crop_rgb(goal_raw_rgb)
        goal_model_rgb = self._resize_crop_to_model_input(goal_crop_rgb)
        return self._rgb_to_gray_image(goal_model_rgb)

    def _build_rendered_goal_image(self) -> np.ndarray:
        desired_T_marker2camera = self._get_goal_target2camera()
        goal_raw_rgb = self._render_toy_horse_raw_rgb(desired_T_marker2camera)
        goal_crop_rgb = self._center_crop_rgb(goal_raw_rgb)
        goal_model_rgb = self._resize_crop_to_model_input(goal_crop_rgb)
        return self._rgb_to_gray_image(goal_model_rgb)

    def _build_drawer_goal_image(self) -> np.ndarray:
        goal_raw_rgb = self._render_drawer_raw_rgb(self._get_goal_target2camera())
        goal_crop_rgb = self._center_crop_rgb(goal_raw_rgb)
        goal_model_rgb = self._resize_crop_to_model_input(goal_crop_rgb)
        return self._rgb_to_gray_image(goal_model_rgb)

    def get_image_obs(self) -> np.ndarray:
        return self.get_camera_image()

    def _sanitize_feature_points(self, pts: np.ndarray) -> np.ndarray:
        sanitized = np.array(pts, dtype=np.float32, copy=True)
        if sanitized.ndim != 2 or sanitized.shape[1] != 2:
            return np.tile(self.invalid_point_fill_value, (self.num_feature_points, 1))
        for idx in range(sanitized.shape[0]):
            if not np.isfinite(sanitized[idx]).all():
                sanitized[idx] = self.invalid_point_fill_value
        return sanitized


    def check_out_of_FOV(self, pts: np.ndarray) -> bool:
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
            return True
        if not np.isfinite(pts).all():
            return True
        if np.any(pts[:, 0] < 0.0) or np.any(pts[:, 0] > (self.image_width - 1)):
            return True
        if np.any(pts[:, 1] < 0.0) or np.any(pts[:, 1] > (self.image_height - 1)):
            return True
        return False

    def _is_well_visible(self, pts: np.ndarray) -> bool:
        if self.check_out_of_FOV(pts):
            return False
        if self._mean_edge_length(pts) < self.min_visible_edge_pixels:
            return False
        return True

    def reset(self) -> None:
        max_reset_attempts = 1000
        for _ in range(max_reset_attempts):
            self.marker_zero_pt_pos, self.marker_zero_pt_ori = self._sample_object()
            self._reset_target_pose(self.marker_zero_pt_pos, self.marker_zero_pt_ori)
            if self.target_type == "drawer":
                self._reset_drawer_robot_pose(0.2,-0.5)

            pts = self.get_feature_pts_in_camera()
            if not self._is_well_visible(pts):
                continue

            self.terminated_flag = False
            self.out_of_fov_flag = False
            return
        raise RuntimeError(
            f"IBVS task reset failed after 1000 attempts: could not sample a visible {self.target_type} target."
        )

    def get_obs(self) -> np.ndarray:
        return self.get_achieved_goal()

    def get_achieved_goal(self) -> np.ndarray:
        pts = self.get_feature_pts_in_camera()
        self.out_of_fov_flag = self.check_out_of_FOV(pts)
        self.terminated_flag = False
        pts = self._sanitize_feature_points(pts)
        return pts.flatten().astype(np.float32)



    def is_terminated(self) -> bool:
        return self.terminated_flag

    def _sample_goal(self) -> np.ndarray:
        if self.target_type == "drawer":
            desired_points2camera = self._get_goal_target2camera() @ self.features_pts2marker_zero_pt
            """
            [57.319 56.773 26.558 40.019 10.832  7.1  ]
            """
            goal = np.array(
                [
                    [  [57.319,56.773],
                       [26.558,40.019],
                       [10.832,7.1],
                       ]
                ],
                dtype=np.float32,
            )
            return goal.reshape(-1).astype(np.float32)

        if self.target_type == "toy_horse":
            goal = np.array(
                [
                    [  [17.862072, 27.475859],
                       [50.459427, 19.507557],
                       [38.735714, 48.107143],
                       [20.285717, 48.107143],]
                ],
                dtype=np.float32,
            )

            return goal.reshape(-1).astype(np.float32)

        goal = np.array(
            [
                [[19.,  19.],
                 [45.875, 19.],
                 [45.875, 45.875],
                 [19.,    45.875]]
            ],
            dtype=np.float32,
        )


        return goal.reshape(-1).astype(np.float32)

    def _sample_object(self) -> Tuple[list, Tuple[float, float, float, float]]:
        if self.target_type == "drawer":
            rng = getattr(self, "np_random", np.random)
            x, y, z = map(lambda value_range: rng.uniform(value_range[0], value_range[1]), self.marker_pos_range)
            yaw_offset = rng.uniform(-self.drawer_yaw_range, self.drawer_yaw_range)
            orientation = self.physics_client.getQuaternionFromEuler([0.0, 0.0, self.drawer_base_yaw + yaw_offset])
            return [x, y, z], orientation

        roll_angle_range, pitch_angle_range, yaw_angle_range = self.rpy_angle_range
        rng = getattr(self, "np_random", np.random)
        x, y, z = map(lambda value_range: rng.uniform(value_range[0], value_range[1]), self.marker_pos_range)
        roll = rng.uniform(-roll_angle_range, roll_angle_range)
        pitch = rng.uniform(-pitch_angle_range, pitch_angle_range)
        yaw = rng.uniform(-yaw_angle_range, yaw_angle_range)
        orientation = self.physics_client.getQuaternionFromEuler([roll, pitch, yaw])
        return [x, y, z], orientation

    def _reset_target_pose(
        self,
        position: list | np.ndarray,
        orientation: Tuple[float, float, float, float] | list | np.ndarray,
    ) -> None:
        self.physics_client.resetBasePositionAndOrientation(self.marker_zero_pt, position, orientation)
        for body_id in self.extra_target_body_ids:
            self.physics_client.resetBasePositionAndOrientation(body_id, position, orientation)


    def _get_drawer_reset_camera2world(
        self,
        face_distance: Optional[float] = None,
        end_effector_yaw: Optional[float] = None,
    ) -> np.ndarray:
        if face_distance is None:
            face_distance = self.drawer_reset_face_distance
        if end_effector_yaw is None:
            end_effector_yaw = self.drawer_reset_end_effector_yaw
        T_marker2world = self.getT_marker_zero_pt2world()
        T_camera2marker = np.eye(4, dtype=np.float32)
        T_camera2marker[:3, :3] = self._build_drawer_camera_rotation_in_target(end_effector_yaw)
        T_camera2marker[:3, 3] = self._build_drawer_camera_position_in_target(
            face_distance=face_distance,
            camera_height=self.drawer_reset_camera_height,
        )
        return T_marker2world @ T_camera2marker

    def _reset_drawer_robot_pose(
        self,
        face_distance: Optional[float] = None,
        end_effector_yaw: Optional[float] = None,
    ) -> None:
        self.sim.set_joint_angles(
            "panda",
            joints=np.array([0, 1, 2, 3, 4, 5, 6, 9, 10]),
            angles=self.drawer_reset_ik_seed_angles,
        )

        # T_camera2world = self._get_drawer_reset_camera2world(
        #     face_distance=face_distance,
        #     end_effector_yaw=end_effector_yaw,
        # )
        # camera_position = T_camera2world[:3, 3].astype(np.float32)
        # camera_rotation = T_camera2world[:3, :3].astype(np.float32)
        # camera_orientation = self._matrix_to_pybullet_quaternion(camera_rotation)
        # ik_solution = self.physics_client.calculateInverseKinematics(
        #     self.arm_id,
        #     12,
        #     targetPosition=camera_position.tolist(),
        #     targetOrientation=camera_orientation,
        # )
        # target_angles = np.array(list(ik_solution[:7]) + [0.0, 0.0], dtype=np.float32)
        #
        # self.sim.set_joint_angles(
        #     "panda",
        #     joints=np.array([0, 1, 2, 3, 4, 5, 6, 9, 10]),
        #     angles=target_angles,
        # )

    def is_success(
        self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info: Dict[str, Any] = {}
    ) -> np.ndarray:
        d = self.compute_mean_feature_distance(achieved_goal, desired_goal)
        return np.array(d < self.pixel_dist_threshold, dtype=bool)

    def compute_error(self) -> Tuple[np.float32, np.float32]:
        achieved_goal = self.get_achieved_goal()
        desired_goal = self.get_goal()
        d_list = []
        for i in range(int(len(achieved_goal) / 2)):
            d = distance(achieved_goal[i * 2 : i * 2 + 2], desired_goal[i * 2 : i * 2 + 2])
            d_list.append(d)
        d_all = distance(achieved_goal, desired_goal)
        return np.mean(d_list), d_all

    def compute_mean_feature_distance(self, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> np.float32:
        d = 0.0
        num_points = int(len(achieved_goal) / 2)
        for i in range(num_points):
            d += distance(achieved_goal[i * 2 : i * 2 + 2], desired_goal[i * 2 : i * 2 + 2])
        d = d / num_points
        return np.float32(d)

    def compute_missing_feature_penalty(self, achieved_goal: np.ndarray) -> np.float32:
        pts = achieved_goal.reshape(-1, 2)
        missing = 0
        for pt in pts:
            if (not np.isfinite(pt).all()) or pt[0] < 0.0 or pt[0] > (self.image_width - 1) or pt[1] < 0.0 or pt[1] > (
                self.image_height - 1
            ):
                missing += 1
        return np.float32(self.missing_feature_penalty_scale * (missing / max(len(pts), 1)))

    def _reward_mean_distance(self, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> np.float32:
        """Mean point distance used only by the reward.

        Every per-point distance is capped at ``max_feature_distance``, and
        non-finite points contribute a fixed maximum distance.  This keeps the
        reward bounded when the target leaves the image or gets too close to
        the camera (those points are sanitized to [-64, -64] upstream).
        """
        pts = np.asarray(achieved_goal, dtype=np.float32).reshape(-1, 2)
        goal = np.asarray(desired_goal, dtype=np.float32).reshape(-1, 2)
        valid = np.isfinite(pts).all(axis=1) & np.isfinite(goal).all(axis=1)
        distances = np.full(pts.shape[0], self.max_feature_distance, dtype=np.float32)
        if np.any(valid):
            valid_distances = np.linalg.norm(pts[valid] - goal[valid], axis=1)
            distances[valid] = np.minimum(valid_distances, self.max_feature_distance)
        return np.float32(np.mean(distances))

    def compute_dense_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> np.float32:
        mean_distance = self._reward_mean_distance(achieved_goal, desired_goal)
        shaped_reward = -mean_distance / self.dense_reward_scale
        if self.success_bonus_ramp_pixels > self.pixel_dist_threshold:
            ramp = (self.success_bonus_ramp_pixels - mean_distance) / (
                self.success_bonus_ramp_pixels - self.pixel_dist_threshold
            )
            success_bonus = self.dense_success_bonus * float(np.clip(ramp, 0.0, 1.0))
        else:
            success_bonus = self.dense_success_bonus if mean_distance < self.pixel_dist_threshold else 0.0
        missing_penalty = self.compute_missing_feature_penalty(achieved_goal)
        return np.float32(shaped_reward + success_bonus - missing_penalty)


    def compute_reward(
        self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info: Dict[str, Any] = {}
    ) -> np.ndarray:

        d = self._reward_mean_distance(achieved_goal, desired_goal)
        missing_penalty = self.compute_missing_feature_penalty(achieved_goal)
        if self.reward_type == "sparse":
            base_reward = -np.array(d > self.pixel_dist_threshold, dtype=np.float32)
            return np.float32(base_reward - missing_penalty)
        if self.reward_type == "dense":
            return self.compute_dense_reward(achieved_goal, desired_goal)
        raise ValueError(f"Unsupported reward_type: {self.reward_type}")

    def getT_marker_zero_pt2camera(self) -> np.ndarray:
        T_camera2world = get_T2world_from_link_id(self.arm_id, 12, client=self.physics_client)
        T_marker_zero_pt2world = get_T2world_from_body_id(self.marker_zero_pt, client=self.physics_client)
        T_marker_zero_pt2camera = get_inv_T_fromT(T_camera2world) @ T_marker_zero_pt2world
        return T_marker_zero_pt2camera

    def getT_camera2marker_zero_pt(self) -> np.ndarray:
        return get_inv_T_fromT(self.getT_marker_zero_pt2camera())

    def getT_marker_zero_pt2world(self) -> np.ndarray:
        return get_T2world_from_body_id(self.marker_zero_pt, client=self.physics_client)

    def getT_target_camera2world(self) -> np.ndarray:
        T_marker2camera = self._get_goal_target2camera()
        T_camera2marker = get_inv_T_fromT(T_marker2camera)
        return self.getT_marker_zero_pt2world() @ T_camera2marker

    def get_feature_points2camera(self) -> np.ndarray:
        points2camera = self.getT_marker_zero_pt2camera() @ self.features_pts2marker_zero_pt
        return points2camera[:3, :]

    def getT_camera2world(self) -> np.ndarray:
        return get_T2world_from_link_id(self.arm_id, 12, client=self.physics_client)

    def get_feature_points2world(self) -> np.ndarray:
        points2world = self.getT_marker_zero_pt2world() @ self.features_pts2marker_zero_pt
        return points2world[:3, :]

    def draw_target_frame(
        self,
        axis_length: float = 0.05,
        line_width: float = 2.5,
        show_label: bool = True,
    ) -> None:
        if self.sim.connection_mode != pybullet.GUI:
            return

        target2world = self.getT_marker_zero_pt2world()
        origin = target2world[:3, 3]
        rotation = target2world[:3, :3]
        x_end = origin + rotation[:, 0] * axis_length
        y_end = origin + rotation[:, 1] * axis_length
        z_end = origin + rotation[:, 2] * axis_length

        self.target_frame_debug_ids["x"] = self.physics_client.addUserDebugLine(
            origin.tolist(),
            x_end.tolist(),
            lineColorRGB=[1, 0, 0],
            lineWidth=line_width,
            replaceItemUniqueId=self.target_frame_debug_ids["x"],
        )
        self.target_frame_debug_ids["y"] = self.physics_client.addUserDebugLine(
            origin.tolist(),
            y_end.tolist(),
            lineColorRGB=[0, 1, 0],
            lineWidth=line_width,
            replaceItemUniqueId=self.target_frame_debug_ids["y"],
        )
        self.target_frame_debug_ids["z"] = self.physics_client.addUserDebugLine(
            origin.tolist(),
            z_end.tolist(),
            lineColorRGB=[0, 0, 1],
            lineWidth=line_width,
            replaceItemUniqueId=self.target_frame_debug_ids["z"],
        )
        if show_label:
            self.target_frame_debug_ids["text"] = self.physics_client.addUserDebugText(
                text=self.target_type,
                textPosition=(origin + np.array([0.0, 0.0, axis_length * 1.2], dtype=np.float32)).tolist(),
                textColorRGB=[0, 0, 0],
                textSize=1.3,
                replaceItemUniqueId=self.target_frame_debug_ids["text"],
            )

    def draw_feature_point_frames(
        self,
        axis_length: float = 0.025,
        line_width: float = 2.0,
        show_labels: bool = True,
    ) -> None:
        if self.sim.connection_mode != pybullet.GUI:
            return

        target2world = self.getT_marker_zero_pt2world()
        rotation = target2world[:3, :3]
        points_world = self.get_feature_points2world().T
        while len(self.feature_point_debug_ids) < len(points_world):
            self.feature_point_debug_ids.append({"x": -1, "y": -1, "z": -1, "text": -1})

        for idx, origin in enumerate(points_world):
            item_ids = self.feature_point_debug_ids[idx]
            x_end = origin + rotation[:, 0] * axis_length
            y_end = origin + rotation[:, 1] * axis_length
            z_end = origin + rotation[:, 2] * axis_length
            item_ids["x"] = self.physics_client.addUserDebugLine(
                origin.tolist(),
                x_end.tolist(),
                lineColorRGB=[1, 0, 0],
                lineWidth=line_width,
                replaceItemUniqueId=item_ids["x"],
            )
            item_ids["y"] = self.physics_client.addUserDebugLine(
                origin.tolist(),
                y_end.tolist(),
                lineColorRGB=[0, 1, 0],
                lineWidth=line_width,
                replaceItemUniqueId=item_ids["y"],
            )
            item_ids["z"] = self.physics_client.addUserDebugLine(
                origin.tolist(),
                z_end.tolist(),
                lineColorRGB=[0, 0, 1],
                lineWidth=line_width,
                replaceItemUniqueId=item_ids["z"],
            )
            if show_labels:
                item_ids["text"] = self.physics_client.addUserDebugText(
                    text=f"P{idx + 1}",
                    textPosition=(origin + np.array([0.0, 0.0, axis_length * 1.1], dtype=np.float32)).tolist(),
                    textColorRGB=[0, 0, 0],
                    textSize=1.2,
                    replaceItemUniqueId=item_ids["text"],
                )

    def get_feature_pts_in_camera(self) -> np.ndarray:
        points2camera = self.get_feature_points2camera()
        return self._project_points(points2camera)

    def get_dof_pos_vel(self) -> Tuple[list, list]:
        joints_pos = [self.physics_client.getJointState(self.arm_id, i)[0] for i in range(7)]
        joints_vel = [self.physics_client.getJointState(self.arm_id, i)[1] for i in range(7)]
        for i in [9, 10]:
            joints_pos.append(self.physics_client.getJointState(self.arm_id, i)[0])
            joints_vel.append(self.physics_client.getJointState(self.arm_id, i)[1])
        return joints_pos, joints_vel

    def get_Jacobian(self) -> np.ndarray:
        joints_pos, joints_vel = self.get_dof_pos_vel()
        jacobian_tuple = self.physics_client.calculateJacobian(
            self.arm_id,
            12,
            [0, 0, 0],
            objPositions=joints_pos,
            objVelocities=joints_vel,
            objAccelerations=[0] * 9,
        )
        jacobian_array = np.array(jacobian_tuple)
        return jacobian_array[:, :, :7].reshape(-1, 7)

    def _get_camera_pose(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        camera_state = self.physics_client.getLinkState(self.arm_id, 12, computeForwardKinematics=True)
        target_state = self.physics_client.getLinkState(self.arm_id, 13, computeForwardKinematics=True)

        camera_pos = np.array(camera_state[0], dtype=np.float32)
        camera_orn = np.array(camera_state[1], dtype=np.float32)
        camera_rot = np.array(self.physics_client.getMatrixFromQuaternion(camera_orn)).reshape(3, 3)
        camera_target_pos = np.array(target_state[0], dtype=np.float32)
        camera_up_vector = camera_rot @ np.array([0.0, -1.0, 0.0], dtype=np.float32)
        return camera_pos, camera_target_pos, camera_up_vector

    def _render_camera_rgba_image(self) -> np.ndarray:
        self.step += 1
        camera_pos, camera_target_pos, camera_up_vector = self._get_camera_pose()
        view_matrix = self.physics_client.computeViewMatrix(
            cameraEyePosition=camera_pos.tolist(),
            cameraTargetPosition=camera_target_pos.tolist(),
            cameraUpVector=camera_up_vector.tolist(),
        )
        projection_matrix = self.physics_client.computeProjectionMatrixFOV(
            fov=self.camera_params["fov"],
            aspect=self.camera_params["image_width"] / self.camera_params["image_height"],
            nearVal=self.camera_params["nearVal"],
            farVal=self.camera_params["farVal"],
        )
        _, _, rgba_img, _, _ = self.physics_client.getCameraImage(
            width=self.raw_image_width,
            height=self.raw_image_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            shadow=False,
            renderer=(
                self.physics_client.ER_TINY_RENDERER
                if self.sim.connection_mode == pybullet.DIRECT
                else self.camera_renderer
            ),
        )
        return np.array(rgba_img).reshape(self.raw_image_height, self.raw_image_width, 4).astype(np.uint8)

    def get_raw_camera_image(self) -> np.ndarray:
        if self.sim.connection_mode == pybullet.DIRECT and self.target_type == "apriltag":
            raw_rgb = np.full(
                (self.raw_image_height, self.raw_image_width, 3),
                self.software_render_background,
                dtype=np.uint8,
            )
            raw_rgb = self._render_apriltag_overlay(raw_rgb)
            alpha = np.full((self.raw_image_height, self.raw_image_width, 1), 255, dtype=np.uint8)
            return np.concatenate([raw_rgb, alpha], axis=-1)
        if self.sim.connection_mode == pybullet.DIRECT and self.target_type == "toy_horse":
            raw_rgb = self._render_toy_horse_raw_rgb(self.getT_marker_zero_pt2camera())
            alpha = np.full((self.raw_image_height, self.raw_image_width, 1), 255, dtype=np.uint8)
            return np.concatenate([raw_rgb, alpha], axis=-1)
        if self.sim.connection_mode == pybullet.DIRECT and self.target_type == "drawer":
            raw_rgb = self._render_drawer_raw_rgb(self.getT_marker_zero_pt2camera())
            alpha = np.full((self.raw_image_height, self.raw_image_width, 1), 255, dtype=np.uint8)
            return np.concatenate([raw_rgb, alpha], axis=-1)
        return self._render_camera_rgba_image()

    def get_camera_image(
        self,
        use_canny: bool = True,
        canny_threshold1: int = 40,
        canny_threshold2: int = 200,
    ) -> np.ndarray:
        camera_rgb = self.get_camera_rgb_image()
        if use_canny:
            gray_image = self._rgb_to_gray_image(camera_rgb, binarize=False)
            return self._gray_to_canny_image(
                gray_image,
                threshold1=canny_threshold1,
                threshold2=canny_threshold2,
            )
        return self._rgb_to_gray_image(camera_rgb)

    def get_camera_rgb_image(self) -> np.ndarray:
        raw_rgba = self.get_raw_camera_image()
        raw_rgb = raw_rgba[:, :, :3]
        cropped_rgb = self._center_crop_rgb(raw_rgb)
        return self._resize_crop_to_model_input(cropped_rgb)

    def get_goal_image(self) -> np.ndarray:
        return self.goal_image.copy()

    def save_goal_image(self, output_path: str) -> str:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        goal_image = self.get_goal_image()[:, :, 0]
        if not cv2.imwrite(str(output), goal_image):
            raise RuntimeError(f"Failed to save goal image to {output}")
        return str(output.resolve())

    def detect_apriltag(self, image: np.ndarray, min_detect_size: int = 512) -> Optional[np.ndarray]:
        if image.ndim == 3 and image.shape[-1] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        scale = 1.0
        longest_side = max(gray.shape[:2])
        if longest_side < min_detect_size:
            scale = min_detect_size / float(longest_side)
            gray = cv2.resize(
                gray,
                (int(round(gray.shape[1] * scale)), int(round(gray.shape[0] * scale))),
                interpolation=cv2.INTER_NEAREST,
            )
        corners, ids, _ = self._apriltag_detector.detectMarkers(gray)
        if ids is None:
            return None
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            if int(marker_id) == self.tag_id:
                return (marker_corners.reshape(-1, 2) / scale).astype(np.float32)
        return None

    def _empty_quad(self) -> np.ndarray:
        return np.full((4, 2), np.nan, dtype=np.float32)

    def _crop_to_model_points(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, dtype=np.float32) * (self.image_width / self.crop_size)

    def _model_to_crop_points(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, dtype=np.float32) * (self.crop_size / self.image_width)

    def _raw_to_crop_points(self, pts: np.ndarray) -> np.ndarray:
        crop_pts = np.asarray(pts, dtype=np.float32).copy()
        crop_pts[:, 0] -= self.crop_x0
        crop_pts[:, 1] -= self.crop_y0
        return crop_pts

    def _compute_quad_error(self, reference: np.ndarray, candidate: np.ndarray) -> Tuple[np.ndarray, np.float32]:
        if (
            reference.shape != (4, 2)
            or candidate.shape != (4, 2)
            or not np.isfinite(reference).all()
            or not np.isfinite(candidate).all()
        ):
            return np.full(4, np.nan, dtype=np.float32), np.float32(np.nan)
        per_corner = np.linalg.norm(reference - candidate, axis=1).astype(np.float32)
        return per_corner, np.float32(np.mean(per_corner))

    def _align_quad_order(self, reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
        if reference.shape != (4, 2) or candidate.shape != (4, 2):
            return candidate
        candidates = []
        for offset in range(4):
            candidates.append(np.roll(candidate, -offset, axis=0))
        flipped = candidate[::-1]
        for offset in range(4):
            candidates.append(np.roll(flipped, -offset, axis=0))
        best = candidate
        best_error = np.inf
        for quad in candidates:
            error = np.mean(np.linalg.norm(reference - quad, axis=1))
            if error < best_error:
                best_error = error
                best = quad
        return best

    def compare_projected_and_detected_corners(
        self,
        print_result: bool = True,
        return_image: bool = False,
    ) -> Dict[str, Any]:
        raw_rgb = self.get_raw_camera_image()[:, :, :3]
        cropped_rgb = self._center_crop_rgb(raw_rgb)
        model_rgb = self._resize_crop_to_model_input(cropped_rgb)
        model_gray = self._rgb_to_gray_image(model_rgb)
        projected_64 = self.get_feature_pts_in_camera().astype(np.float32)
        projected_crop = self._model_to_crop_points(projected_64)
        projected_raw = projected_crop + np.array([self.crop_x0, self.crop_y0], dtype=np.float32)
        empty_quad = self._empty_quad()

        result = {
            "projected_64": projected_64,
            "projected_crop": projected_crop,
            "projected_raw": projected_raw,
        }

        if self.target_type != "apriltag":
            result.update(
                {
                    "direct_raw": empty_quad.copy(),
                    "direct_raw_crop": empty_quad.copy(),
                    "direct_raw_64": empty_quad.copy(),
                    "direct_raw_error_px": np.full(4, np.nan, dtype=np.float32),
                    "direct_raw_mean_error_px": np.float32(np.nan),
                    "direct_crop": empty_quad.copy(),
                    "direct_crop_64": empty_quad.copy(),
                    "direct_crop_error_px": np.full(4, np.nan, dtype=np.float32),
                    "direct_crop_mean_error_px": np.float32(np.nan),
                    "direct_model_64": empty_quad.copy(),
                    "direct_model_error_px": np.full(4, np.nan, dtype=np.float32),
                    "direct_model_mean_error_px": np.float32(np.nan),
                    "detected_rectified": empty_quad.copy(),
                    "detected_crop": empty_quad.copy(),
                    "detected_64": empty_quad.copy(),
                    "rectified_error_px": np.full(4, np.nan, dtype=np.float32),
                    "mean_error_px": np.float32(np.nan),
                }
            )
            if print_result:
                print("[corner-compare] AprilTag detector is only available for target_type='apriltag'")
            if return_image:
                compare_image = cv2.cvtColor(model_gray[:, :, 0], cv2.COLOR_GRAY2BGR)
                compare_image = cv2.resize(
                    compare_image,
                    (self.image_width * self.display_scale, self.image_height * self.display_scale),
                    interpolation=cv2.INTER_NEAREST,
                )
                self._draw_quad(compare_image, projected_64 * self.display_scale, color=(255, 0, 0), radius=3)
                result["compare_image"] = compare_image
            return result

        if self.check_out_of_FOV(projected_64):
            result.update(
                {
                    "direct_raw_64": empty_quad.copy(),
                    "direct_crop_64": empty_quad.copy(),
                    "direct_model_64": empty_quad.copy(),
                    "detected_64": empty_quad.copy(),
                    "detected_crop": empty_quad.copy(),
                    "mean_error_px": np.float32(np.nan),
                }
            )
            if print_result:
                print("[corner-compare] projected corners are out of FOV")
            if return_image:
                compare_image = cv2.cvtColor(model_gray[:, :, 0], cv2.COLOR_GRAY2BGR)
                compare_image = cv2.resize(
                    compare_image,
                    (self.image_width * self.display_scale, self.image_height * self.display_scale),
                    interpolation=cv2.INTER_NEAREST,
                )
                result["compare_image"] = compare_image
            return result

        direct_raw = self.detect_apriltag(raw_rgb)
        if direct_raw is not None:
            direct_raw = self._align_quad_order(projected_raw, direct_raw)
            direct_raw_crop = self._raw_to_crop_points(direct_raw)
            direct_raw_64 = self._crop_to_model_points(direct_raw_crop)
            direct_raw_error_px, direct_raw_mean_error_px = self._compute_quad_error(projected_64, direct_raw_64)
        else:
            direct_raw_crop = empty_quad.copy()
            direct_raw_64 = empty_quad.copy()
            direct_raw_error_px = np.full(4, np.nan, dtype=np.float32)
            direct_raw_mean_error_px = np.float32(np.nan)

        direct_crop = self.detect_apriltag(cropped_rgb)
        if direct_crop is not None:
            direct_crop = self._align_quad_order(projected_crop, direct_crop)
            direct_crop_64 = self._crop_to_model_points(direct_crop)
            direct_crop_error_px, direct_crop_mean_error_px = self._compute_quad_error(projected_64, direct_crop_64)
        else:
            direct_crop_64 = empty_quad.copy()
            direct_crop_error_px = np.full(4, np.nan, dtype=np.float32)
            direct_crop_mean_error_px = np.float32(np.nan)

        direct_model = self.detect_apriltag(model_gray[:, :, 0])
        if direct_model is not None:
            direct_model = self._align_quad_order(projected_64, direct_model)
            direct_model_error_px, direct_model_mean_error_px = self._compute_quad_error(projected_64, direct_model)
        else:
            direct_model = empty_quad.copy()
            direct_model_error_px = np.full(4, np.nan, dtype=np.float32)
            direct_model_mean_error_px = np.float32(np.nan)

        square_size = 512
        dst = np.array(
            [[0, 0], [square_size - 1, 0], [square_size - 1, square_size - 1], [0, square_size - 1]],
            dtype=np.float32,
        )
        homography = cv2.getPerspectiveTransform(projected_crop.astype(np.float32), dst)
        rectified = cv2.warpPerspective(
            cropped_rgb,
            homography,
            (square_size, square_size),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        detected_rectified = self.detect_apriltag(rectified, min_detect_size=square_size)

        if detected_rectified is None:
            detected_crop = empty_quad.copy()
            detected_64 = empty_quad.copy()
            rectified_error_px = np.full(4, np.nan, dtype=np.float32)
            mean_error_px = np.float32(np.nan)
        else:
            detected_rectified = self._align_quad_order(dst, detected_rectified)
            inv_h = np.linalg.inv(homography)
            detected_crop = cv2.perspectiveTransform(detected_rectified[None, :, :].astype(np.float32), inv_h)[0]
            detected_64 = self._crop_to_model_points(detected_crop)
            rectified_error_px, mean_error_px = self._compute_quad_error(projected_64, detected_64)

        result.update(
            {
                "direct_raw": direct_raw if direct_raw is not None else empty_quad.copy(),
                "direct_raw_crop": direct_raw_crop.astype(np.float32),
                "direct_raw_64": direct_raw_64.astype(np.float32),
                "direct_raw_error_px": direct_raw_error_px,
                "direct_raw_mean_error_px": direct_raw_mean_error_px,
                "direct_crop": direct_crop if direct_crop is not None else empty_quad.copy(),
                "direct_crop_64": direct_crop_64.astype(np.float32),
                "direct_crop_error_px": direct_crop_error_px,
                "direct_crop_mean_error_px": direct_crop_mean_error_px,
                "direct_model_64": direct_model.astype(np.float32),
                "direct_model_error_px": direct_model_error_px,
                "direct_model_mean_error_px": direct_model_mean_error_px,
                "detected_rectified": detected_rectified if detected_rectified is not None else empty_quad.copy(),
                "detected_crop": detected_crop.astype(np.float32),
                "detected_64": detected_64.astype(np.float32),
                "rectified_error_px": rectified_error_px,
                "mean_error_px": mean_error_px,
            }
        )

        if print_result:
            def _print_quad(name: str, quad: np.ndarray, err: Optional[np.ndarray] = None, mean_err: Optional[np.float32] = None) -> None:
                if quad.shape != (4, 2) or not np.isfinite(quad).all():
                    print(f"[corner-compare] {name}: None")
                    return
                print(f"[corner-compare] {name}:\n{np.array2string(quad, precision=3, suppress_small=True)}")
                if err is not None and mean_err is not None:
                    print(
                        f"[corner-compare] {name}_error_px:"
                        f" {np.array2string(err, precision=3, suppress_small=True)},"
                        f" mean={float(mean_err):.3f}"
                    )

            _print_quad("projected_64", projected_64)
            _print_quad("direct_raw_64", direct_raw_64, direct_raw_error_px, direct_raw_mean_error_px)
            _print_quad("direct_crop_64", direct_crop_64, direct_crop_error_px, direct_crop_mean_error_px)
            _print_quad("direct_model_64", direct_model, direct_model_error_px, direct_model_mean_error_px)
            _print_quad("rectified_detected_64", detected_64, rectified_error_px, mean_error_px)

        if return_image:
            compare_image = cv2.cvtColor(model_gray[:, :, 0], cv2.COLOR_GRAY2BGR)
            compare_image = cv2.resize(
                compare_image,
                (self.image_width * self.display_scale, self.image_height * self.display_scale),
                interpolation=cv2.INTER_NEAREST,
            )
            self._draw_quad(compare_image, projected_64 * self.display_scale, color=(255, 0, 0), radius=3)
            self._draw_quad(compare_image, direct_model * self.display_scale, color=(0, 0, 255), radius=2)
            self._draw_quad(compare_image, detected_64 * self.display_scale, color=(0, 255, 255), radius=2)
            result["compare_image"] = compare_image

        return result

    def _draw_quad(self, image: np.ndarray, pts: np.ndarray, color: Tuple[int, int, int], radius: int) -> None:
        if pts is None or pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
            return
        if not np.isfinite(pts).all():
            return
        pts_int = np.round(pts).astype(np.int32)
        if pts_int.shape[0] == 4:
            cv2.polylines(image, [pts_int], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)
        for pt in pts_int:
            cv2.circle(image, tuple(pt), radius, color, -1, lineType=cv2.LINE_AA)

    def _draw_point_indices(
        self,
        image: np.ndarray,
        pts: np.ndarray,
        color: Tuple[int, int, int],
        offset: Tuple[int, int] = (4, -4),
    ) -> None:
        if pts is None or pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 1:
            return
        if not np.isfinite(pts).all():
            return
        pts_int = np.round(pts).astype(np.int32)
        for idx, pt in enumerate(pts_int, start=1):
            text_pos = (int(pt[0] + offset[0]), int(pt[1] + offset[1]))
            cv2.putText(
                image,
                str(idx),
                text_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                lineType=cv2.LINE_AA,
            )


    def display_camera_image(
        self,
        detect_markers: bool = False,
        display_target_points: bool = False,
        save_trajectory: bool = False,
    ) -> np.ndarray:
        del save_trajectory
        model_gray = self.get_camera_image()
        display_bgr = cv2.cvtColor(model_gray[:, :, 0], cv2.COLOR_GRAY2BGR)
        display_bgr = cv2.resize(
            display_bgr,
            (self.image_width * self.display_scale, self.image_height * self.display_scale),
            interpolation=cv2.INTER_NEAREST,
        )

        current_pts = self.get_feature_pts_in_camera()
        target_pts = self.get_goal().reshape(-1, 2)
        scaled_current_pts = current_pts * self.display_scale
        scaled_target_pts = target_pts * self.display_scale

        # Analytic current feature points from target geometry.
        self._draw_quad(display_bgr, scaled_current_pts, color=(255, 0, 0), radius=3)
        self._draw_point_indices(display_bgr, scaled_current_pts, color=(255, 0, 0), offset=(5, -5))

        if display_target_points:
            self._draw_quad(display_bgr, scaled_target_pts, color=(0, 255, 0), radius=3)
            self._draw_point_indices(display_bgr, scaled_target_pts, color=(0, 255, 0), offset=(5, 14))

        if detect_markers and self.target_type == "apriltag":
            compare = self.compare_projected_and_detected_corners(print_result=False, return_image=False)
            if np.isfinite(compare["direct_model_64"]).all():
                self._draw_quad(display_bgr, compare["direct_model_64"] * self.display_scale, color=(0, 0, 255), radius=2)

            # if np.isfinite(compare["detected_64"]).all():
            #     self._draw_quad(display_bgr, compare["detected_64"] * self.display_scale, color=(0, 255, 255), radius=2)

        cv2.imshow(f"hand_eye_{self.target_type}_64x64", display_bgr)
        cv2.waitKey(1)
        return display_bgr

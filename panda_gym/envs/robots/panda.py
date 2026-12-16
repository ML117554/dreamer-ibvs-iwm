from typing import Optional
import numpy as np
from gymnasium import spaces

from panda_gym.envs.core import PyBulletRobot
from panda_gym.pybullet import PyBullet

import pybullet,os

class Panda(PyBulletRobot):
    """Panda robot in PyBullet.

    Args:
        sim (PyBullet): Simulation instance.
        block_gripper (bool, optional): Whether the gripper is blocked. Defaults to False.
        base_position (np.ndarray, optional): Position of the base base of the robot, as (x, y, z). Defaults to (0, 0, 0).
        control_type (str, optional): "ee" to control end-effector displacement or "joints" to control joint angles.
            Defaults to "ee".

    info:
    (0, b'panda_joint1', 0, 7, 6, 1, 0.0, 0.0, -2.9671, 2.9671, 87.0, 2.175, b'panda_link1', (0.0, 0.0, 1.0), (0.0, 0.0, 0.28300000000000003), (0.0, 0.0, 0.0, 1.0), -1)
    (1, b'panda_joint2', 0, 8, 7, 1, 0.0, 0.0, -1.8326, 1.8326, 87.0, 2.175, b'panda_link2', (0.0, 0.0, 1.0), (0.0, 0.04, 0.05), (0.7071067811848163, 0.0, 0.0, 0.7071067811882787), 0)
    (2, b'panda_joint3', 0, 9, 8, 1, 0.0, 0.0, -2.9671, 2.9671, 87.0, 2.175, b'panda_link3', (0.0, 0.0, 1.0), (0.0, -0.276, -0.06), (-0.7071067811848163, 0.0, 0.0, 0.7071067811882787), 1)
    (3, b'panda_joint4', 0, 10, 9, 1, 0.0, 0.0, -3.1416, 0.0, 87.0, 2.175, b'panda_link4', (0.0, 0.0, 1.0), (0.07250000000000001, -0.01, 0.05), (-0.7071067811848163, 0.0, 0.0, 0.7071067811882787), 2)
    (4, b'panda_joint5', 0, 11, 10, 1, 0.0, 0.0, -2.9671, 2.9671, 12.0, 2.61, b'panda_link5', (0.0, 0.0, 1.0), (-0.052500000000000005, 0.354, -0.02), (0.7071067811848163, 0.0, 0.0, 0.7071067811882787), 3)
    (5, b'panda_joint6', 0, 12, 11, 1, 0.0, 0.0, -0.0873, 3.8223, 12.0, 2.61, b'panda_link6', (0.0, 0.0, 1.0), (0.0, -0.04, 0.12), (-0.7071067811848163, 0.0, 0.0, 0.7071067811882787), 4)
    (6, b'panda_joint7', 0, 13, 12, 1, 0.0, 0.0, -2.9671, 2.9671, 12.0, 2.61, b'panda_link7', (0.0, 0.0, 1.0), (0.047999999999999994, 0.0, 0.0), (-0.7071067811848163, 0.0, 0.0, 0.7071067811882787), 5)
    (7, b'panda_joint8', 4, -1, -1, 0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, b'panda_link8', (0.0, 0.0, 0.0), (0.0, 0.0, 0.026999999999999996), (0.0, 0.0, 0.0, 1.0), 6)
    (8, b'panda_hand_joint', 4, -1, -1, 0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, b'panda_hand', (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.38268343236488267, 0.9238795325113726), 7)
    (9, b'panda_finger_joint1', 1, 14, 13, 1, 0.0, 0.0, 0.0, 0.04, 20.0, 0.2, b'panda_leftfinger', (0.0, 1.0, 0.0), (0.0, 0.0, 0.0184), (0.0, 0.0, 0.0, 1.0), 8)
    (10, b'panda_finger_joint2', 1, 15, 14, 1, 0.0, 0.0, 0.0, 0.04, 20.0, 0.2, b'panda_rightfinger', (0.0, -1.0, 0.0), (0.0, 0.0, 0.0184), (0.0, 0.0, 0.0, 1.0), 8)
    (11, b'panda_grasptarget_hand', 4, -1, -1, 0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, b'panda_grasptarget', (0.0, 0.0, 0.0), (0.0, 0.0, 0.065), (0.0, 0.0, 0.0, 1.0), 8)
    (12, b'camera_joint', 4, -1, -1, 0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, b'camera_link', (0.0, 0.0, 0.0), (0.1, 0.0, -0.2), (0.0, 0.0, 0.0, 1.0), 11)
    (13, b'camera_target_joint', 4, -1, -1, 0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, b'target_position_virtual_link', (0.0, 0.0, 0.0), (0.0, 0.0, 0.1), (0.0, 0.0, 0.0, 1.0), 12)

    14个joint,5个是fixed的,7个是revolute的关节,2个是prismatic的finger_joint,故自由度是9
    """

    def __init__(
        self,
        sim: PyBullet,
        block_gripper: bool = False,
        base_position: Optional[np.ndarray] = None,
        control_type: str = "ee",
    ) -> None:
        base_position = base_position if base_position is not None else np.zeros(3)
        self.block_gripper = block_gripper
        self.control_type = control_type
        n_action = 3 if self.control_type == "ee" else 7  # control (x, y z) if "ee", else, control the 7 joints
        n_action += 0 if self.block_gripper else 1
        action_space = spaces.Box(-1.0, 1.0, shape=(n_action,), dtype=np.float32)
        # project_dir
        pybullet.setAdditionalSearchPath(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
        super().__init__(
            sim,
            body_name="panda",
            #panda_cbf.urdf中targethand到camera的rpy=(0,0,90),compute_camera_up_vector时也要同时修改
            file_name="materials/panda_back_camera.urdf",
            base_position=base_position,
            action_space=action_space,
            joint_indices=np.array([0, 1, 2, 3, 4, 5, 6, 9, 10]),
            joint_forces=np.array([87.0, 87.0, 87.0, 87.0, 12.0, 120.0, 120.0, 170.0, 170.0]),
        )

        self.fingers_indices = np.array([9, 10])
        """
        self.neutral_joint_values = np.array([0.00, 0.41, 0.00, -1.85, 0.00, 2.26, 0.79, 0.00, 0.00])
        该环境的动作是[vx,vy,vz,vgrip] env.step()中有机械臂末端竖直向下的控制率
        故查看任意初始状态运行一段时间后的关节角度,可以得到末端竖直的关节角度
        """
        # drawer
        self.neutral_joint_values = np.array([0.00, 0.41, 0.00, -1, 0.00, 2.26, 0.79, 0.00, 0.00])

        # apriltag/toy-horse
        #0, -M_PI_4, 0, -3 * M_PI_4, 0, M_PI_2, M_PI_4
        # self.neutral_joint_values = np.array([0,-np.pi/4,0,-3*np.pi/4 ,0,np.pi/2,np.pi/4,0,0])



        self.ee_link = 11
        self.sim.set_lateral_friction(self.body_name, self.fingers_indices[0], lateral_friction=1.0)
        self.sim.set_lateral_friction(self.body_name, self.fingers_indices[1], lateral_friction=1.0)
        self.sim.set_spinning_friction(self.body_name, self.fingers_indices[0], spinning_friction=0.001)
        self.sim.set_spinning_friction(self.body_name, self.fingers_indices[1], spinning_friction=0.001)

    def set_action(self, action: np.ndarray) -> None:
        action = action.copy()  # ensure action don't change
        action = np.clip(action, self.action_space.low, self.action_space.high)
        if self.control_type == "ee":
            ee_displacement = action[:3]
            target_arm_angles = self.ee_displacement_to_target_arm_angles(ee_displacement)
        else:
            arm_joint_ctrl = action[:7]
            target_arm_angles = self.arm_joint_ctrl_to_target_arm_angles(arm_joint_ctrl)

        if self.block_gripper:
            target_fingers_width = 0
        else:
            fingers_ctrl = action[-1] * 0.2  # limit maximum change in position
            fingers_width = self.get_fingers_width()
            target_fingers_width = fingers_width + fingers_ctrl

        target_angles = np.concatenate((target_arm_angles, [target_fingers_width / 2, target_fingers_width / 2]))
        self.control_joints(target_angles=target_angles)

    def ee_displacement_to_target_arm_angles(self, ee_displacement: np.ndarray) -> np.ndarray:
        """Compute the target arm angles from the end-effector displacement.

        Args:
            ee_displacement (np.ndarray): End-effector displacement, as (dx, dy, dy).

        Returns:
            np.ndarray: Target arm angles, as the angles of the 7 arm joints.
        """
        ee_displacement = ee_displacement[:3] * 0.05  # limit maximum change in position
        # get the current position and the target position
        ee_position = self.get_ee_position()
        target_ee_position = ee_position + ee_displacement
        # Clip the height target. For some reason, it has a great impact on learning
        target_ee_position[2] = np.max((0, target_ee_position[2]))
        # compute the new joint angles
        target_arm_angles = self.inverse_kinematics(
            link=self.ee_link, position=target_ee_position, orientation=np.array([1.0, 0.0, 0.0, 0.0])
        )
        target_arm_angles = target_arm_angles[:7]  # remove fingers angles
        return target_arm_angles

    def arm_joint_ctrl_to_target_arm_angles(self, arm_joint_ctrl: np.ndarray) -> np.ndarray:
        """Compute the target arm angles from the arm joint control.

        Args:
            arm_joint_ctrl (np.ndarray): Control of the 7 joints.

        Returns:
            np.ndarray: Target arm angles, as the angles of the 7 arm joints.
        """
        arm_joint_ctrl = arm_joint_ctrl * 0.05  # limit maximum change in position
        # get the current position and the target position
        current_arm_joint_angles = np.array([self.get_joint_angle(joint=i) for i in range(7)])
        target_arm_angles = current_arm_joint_angles + arm_joint_ctrl
        return target_arm_angles

    def get_obs(self) -> np.ndarray:
        # end-effector position and velocity
        ee_position = np.array(self.get_ee_position())
        ee_velocity = np.array(self.get_ee_velocity())
        # fingers opening
        if not self.block_gripper:
            fingers_width = self.get_fingers_width()
            observation = np.concatenate((ee_position, ee_velocity, [fingers_width]))
        else:
            observation = np.concatenate((ee_position, ee_velocity))
        # return np.zeros(6)
        # observation[3:]=0
        return observation

    def get_IBVS_obs(self) -> np.ndarray:
        # ee_obs+joints_obs:(20,)
        ee_joints_obs = np.concatenate([self.get_obs(),self.get_joints_angles(),self.get_joints_velocities()])

        return ee_joints_obs





    def reset(self) -> None:
        self.set_joint_neutral()

    def set_joint_neutral(self) -> None:
        """Set the robot to its neutral pose."""
        self.set_joint_angles(self.neutral_joint_values)

    def get_fingers_width(self) -> float:
        """Get the distance between the fingers."""
        finger1 = self.sim.get_joint_angle(self.body_name, self.fingers_indices[0])
        finger2 = self.sim.get_joint_angle(self.body_name, self.fingers_indices[1])
        return finger1 + finger2

    def get_ee_position(self) -> np.ndarray:
        """Returns the position of the end-effector as (x, y, z)"""
        return self.get_link_position(self.ee_link)

    def get_ee_velocity(self) -> np.ndarray:
        """Returns the velocity of the end-effector as (vx, vy, vz)"""
        return self.get_link_velocity(self.ee_link)


    def get_joints_angles(self):
        """Returns the angles of the 7 joints"""
        return np.array([self.get_joint_angle(i) for i in self.joint_indices[:7]])

    def get_joints_velocities(self):
        """Returns the velocities of the 7 joints"""
        return np.array([self.get_joint_velocity(i) for i in self.joint_indices[:7]])

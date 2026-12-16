import numpy as np

import cv2
import pybullet
import numpy as np
from torch import nn
from transforms3d.quaternions import quat2mat


def _resolve_client(client=None):
    return pybullet if client is None else client


def track_position(body_id, target_position, target_orientation=None, client=None):
    pb = _resolve_client(client)
    if target_orientation is  None:
        target_orientation = pb.getBasePositionAndOrientation(body_id)[1]
    pb.resetBasePositionAndOrientation(body_id, target_position, target_orientation)


def create_object(position=[0, 0, 0], radius=0.1, color=[1, 0, 0, 1], client=None):
    pb = _resolve_client(client)
    sphere_shape = pb.createVisualShape(pb.GEOM_SPHERE, radius=radius, rgbaColor=color)
    # baseMass=0,没有物理属性
    sphere_body = pb.createMultiBody(baseMass=0, baseVisualShapeIndex=sphere_shape, basePosition=position)
    return sphere_body



def Rx(theta):
    """
    Calculate the rotation matrix around the x-axis

    Parameters
    ----------
    theta : float
        Rotation angle [rad]

    Returns
    -------
    numpy.ndarray
        Rotation matrix around the x-axis
    """
    return np.array([[1, 0, 0],
                     [0, np.cos(theta), -np.sin(theta)],
                     [0, np.sin(theta), np.cos(theta)]])


def Ry(theta):
    """
    Calculate the rotation matrix around the y-axis

    Parameters
    ----------
    theta : float
        Rotation angle [rad]

    Returns
    -------
    numpy.ndarray
        Rotation matrix around the y-axis
    """
    return np.array([[np.cos(theta), 0, np.sin(theta)],
                     [0, 1, 0],
                     [-np.sin(theta), 0, np.cos(theta)]])


def Rz(theta):
    """
    Calculate the rotation matrix around the z-axis

    Parameters
    ----------
    theta : float
        Rotation angle [rad]

    Returns
    -------
    numpy.ndarray
        Rotation matrix around the z-axis
    """
    return np.array([[np.cos(theta), -np.sin(theta), 0],
                     [np.sin(theta), np.cos(theta), 0],
                     [0, 0, 1]])


def Hx(theta):
    """
    Calculate the homogeneous transformation matrix around the x-axis

    Parameters
    ----------
    theta : float
        Rotation angle [rad]

    Returns
    -------
    numpy.ndarray
        Homogeneous transformation matrix around the x-axis
    """
    return np.array([[1, 0, 0, 0],
                     [0, np.cos(theta), -np.sin(theta), 0],
                     [0, np.sin(theta), np.cos(theta), 0],
                     [0, 0, 0, 1]])


def Hy(theta):
    """
    Calculate the homogeneous transformation matrix around the y-axis

    Parameters
    ----------
    theta : float
        Rotation angle [rad]

    Returns
    -------
    numpy.ndarray
        Homogeneous transformation matrix around the y-axis
    """
    return np.array([[np.cos(theta), 0, np.sin(theta), 0],
                     [0, 1, 0, 0],
                     [-np.sin(theta), 0, np.cos(theta), 0],
                     [0, 0, 0, 1]])


def Hz(theta):
    """
    Calculate the homogeneous transformation matrix around the z-axis

    Parameters
    ----------
    theta : float
        Rotation angle [rad]

    Returns
    -------
    numpy.ndarray
        Homogeneous transformation matrix around the z-axis
    """
    return np.array([[np.cos(theta), -np.sin(theta), 0, 0],
                     [np.sin(theta), np.cos(theta), 0, 0],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1]])


def Hp(x, y, z):
    """
    Calculate the homogeneous transformation matrix for translation

    Parameters
    ----------
    x : float
        Translation in the x direction
    y : float
        Translation in the y direction
    z : float
        Translation in the z direction

    Returns
    -------
    numpy.ndarray
        Homogeneous transformation matrix for translation
    """
    return np.array([[1, 0, 0, x],
                     [0, 1, 0, y],
                     [0, 0, 1, z],
                     [0, 0, 0, 1]])



def build_mlp(
        input_dim,
        output_dim,
        hidden_units=[64, 64],
        hidden_activation=nn.Tanh(),
        output_activation=None,
):
    layers = []
    units = input_dim
    for next_units in hidden_units:
        layers.append(nn.Linear(units, next_units))
        layers.append(hidden_activation)
        units = next_units
    layers.append(nn.Linear(units, output_dim))
    if output_activation is not None:
        layers.append(output_activation)
    return nn.Sequential(*layers)


def get_T2world_from_link_id(arm_id, link_id, client=None):
    pb = _resolve_client(client)
    pos, orn = pb.getLinkState(arm_id, link_id)[:2]
    # 四元数格式需为 [w, x, y, z]，PyBullet返回的orn格式为 [x, y, z, w]
    w, x, y, z = orn[3], orn[0], orn[1], orn[2]
    rotation_matrix = quat2mat([w, x, y, z])  # 3x3旋转矩阵
    transform_matrix = np.eye(4)
    transform_matrix[:3, :3] = rotation_matrix  # 旋转部分
    transform_matrix[:3, 3] = pos  # 平移部分
    return transform_matrix

def get_T2world_from_body_id(body_id, client=None):
    pb = _resolve_client(client)
    pos, orn = pb.getBasePositionAndOrientation(body_id)
    # 四元数格式需为 [w, x, y, z]，PyBullet返回的orn格式为 [x, y, z, w]
    w, x, y, z = orn[3], orn[0], orn[1], orn[2]
    rotation_matrix = quat2mat([w, x, y, z])  # 3x3旋转矩阵
    transform_matrix = np.eye(4)
    transform_matrix[:3, :3] = rotation_matrix  # 旋转部分
    transform_matrix[:3, 3] = pos  # 平移部分
    return transform_matrix


def get_inv_T_fromT(T):
    inv_T = np.eye(4)
    inv_T[:3, :3] = T[:3, :3].T
    inv_T[:3, 3] = -np.dot(inv_T[:3, :3], T[:3, 3])
    return inv_T


def createR_6x6(R_3x3):
    R_6x6 = np.zeros((6, 6))
    R_6x6[:3, :3] = R_3x3
    R_6x6[3:, 3:] = R_3x3
    return R_6x6











def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute the distance between two array. This function is vectorized.

    Args:
        a (np.ndarray): First array.
        b (np.ndarray): Second array.

    Returns:
        np.ndarray: The distance between the arrays.
    """
    assert a.shape == b.shape,f"a: {a.shape}, b: {b.shape}"
    dist = np.linalg.norm(a - b, axis=-1)
    # round at 1e-6 (ensure determinism and avoid numerical noise)
    return np.round(dist, 6)


def angle_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute the geodesic distance between two array of angles. This function is vectorized.

    Args:
        a (np.ndarray): First array.
        b (np.ndarray): Second array.

    Returns:
        np.ndarray: The geodesic distance between the angles.
    """
    assert a.shape == b.shape
    dist = 1 - np.inner(a, b) ** 2
    return dist

import math
import numpy as np
import copy

HIP_OFFSET = 0.0335
UPPER_LEG_OFFSET = 0.10 # length of link 1
LOWER_LEG_OFFSET = 0.13 # length of link 2

def rotation_matrix(axis, angle):
  """
  Create a 3x3 rotation matrix which rotates about a specific axis

  Args:
    axis:  Array.  Unit vector in the direction of the axis of rotation
    angle: Number. The amount to rotate about the axis in radians

  Returns:
    3x3 rotation matrix as a numpy array
  """
  
  x, y, z = np.asarray(axis).reshape(3)

  K = np.array([
      [0, -z, y],
      [z, 0, -x],
      [-y, x, 0]
  ])

  I = np.eye(3)

  rot_mat = I + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

  return rot_mat

def homogenous_transformation_matrix(axis, angle, v_A):
  """
  Create a 4x4 transformation matrix which transforms from frame A to frame B

  Args:
    axis:  Array.  Unit vector in the direction of the axis of rotation
    angle: Number. The amount to rotate about the axis in radians
    v_A:   Vector. The vector translation from A to B defined in frame A

  Returns:
    4x4 transformation matrix as a numpy array
  """
  
  R = rotation_matrix(axis, angle)
  T = np.eye(4)
  T[:3, :3] = R
  T[:3, 3] = np.asarray(v_A).reshape(3)

  return T

def fk_hip(joint_angles):
  """
  Use forward kinematics equations to calculate the xyz coordinates of the hip
  frame given the joint angles of the robot

  Args:
    joint_angles: numpy array of 3 elements stored in the order [hip_angle, shoulder_angle, 
                  elbow_angle]. Angles are in radians
  Returns:
    4x4 matrix representing the pose of the hip frame in the base frame
  """
  
  hip_angle = joint_angles[0]

  hip_frame = homogenous_transformation_matrix(
      np.array([0, 0, 1]),
      hip_angle,
      np.array([0, 0, 0])
  )
  
  return hip_frame

def fk_shoulder(joint_angles):
  """
  Use forward kinematics equations to calculate the xyz coordinates of the shoulder
  joint given the joint angles of the robot

  Args:
    joint_angles: numpy array of 3 elements stored in the order [hip_angle, shoulder_angle, 
                  elbow_angle]. Angles are in radians
  Returns:
    4x4 matrix representing the pose of the shoulder frame in the base frame
  """
  
  shoulder_angle = joint_angles[1]

  T_hip_shoulder = homogenous_transformation_matrix(
      np.array([0, 1, 0]),
      shoulder_angle,
      np.array([0, -HIP_OFFSET, 0])
  )

  shoulder_frame = fk_hip(joint_angles) @ T_hip_shoulder
  
  return shoulder_frame

def fk_elbow(joint_angles):
  """
  Use forward kinematics equations to calculate the xyz coordinates of the elbow
  joint given the joint angles of the robot

  Args:
    joint_angles: numpy array of 3 elements stored in the order [hip_angle, shoulder_angle, 
                  elbow_angle]. Angles are in radians
  Returns:
    4x4 matrix representing the pose of the elbow frame in the base frame
  """

  elbow_angle = joint_angles[2]

  T_shoulder_elbow = homogenous_transformation_matrix(
      np.array([0, 1, 0]),
      elbow_angle,
      np.array([0, 0, UPPER_LEG_OFFSET])
  )

  elbow_frame = fk_shoulder(joint_angles) @ T_shoulder_elbow
  
  return elbow_frame

def fk_foot(joint_angles):
  """
  Use forward kinematics equations to calculate the xyz coordinates of the foot given 
  the joint angles of the robot

  Args:
    joint_angles: numpy array of 3 elements stored in the order [hip_angle, shoulder_angle, 
                  elbow_angle]. Angles are in radians
  Returns:
    4x4 matrix representing the pose of the end effector frame in the base frame
  """

  T_elbow_foot = np.eye(4)
  T_elbow_foot[:3, 3] = np.array(
      [0, 0, LOWER_LEG_OFFSET]
  )

  end_effector_frame = fk_elbow(joint_angles) @ T_elbow_foot
  
  return end_effector_frame
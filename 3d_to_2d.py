import os
import numpy as np
import json
import copy
class BBox3DTo2DConverter:
    YAW_AXIS = 1

    @staticmethod
    def corners(bboxes_3d) -> np.ndarray:
        if bboxes_3d.size == 0:
            return np.empty((0, 8, 3))

        dims = bboxes_3d[:, 3:6]
        corners_norm = np.stack(np.unravel_index(np.arange(8), [2] * 3), axis=1)
        corners_norm = corners_norm[[0, 1, 3, 2, 4, 5, 7, 6]]
        corners_norm = corners_norm - np.array([0.5, 1, 0.5])

        corners = dims[:, None, :] * corners_norm.reshape((1, 8, 3))
        yaw_angles = bboxes_3d[:, 6]
        corners_rotated = BBox3DTo2DConverter.rotation_3d_in_axis(
            corners, yaw_angles, axis=BBox3DTo2DConverter.YAW_AXIS)

        corners_translated = corners_rotated + bboxes_3d[:, None, :3]
        return corners_translated

    @staticmethod
    def points_cam2img(points_3d, proj_mat, with_depth=False):
        points_shape = list(points_3d.shape)
        points_shape[-1] = 1
        if proj_mat.shape == (3, 3):
            proj_mat_expanded = np.eye(4)
            proj_mat_expanded[:3, :3] = proj_mat
            proj_mat = proj_mat_expanded

        points_4 = np.concatenate([points_3d, np.ones(points_shape)], axis=-1)
        point_2d = np.dot(points_4, proj_mat.T)
        point_2d_res = point_2d[..., :2] / point_2d[..., 2:3]

        if with_depth:
            point_2d_res = np.concatenate([point_2d_res, point_2d[..., 2:3]], axis=-1)

        return point_2d_res

    @staticmethod
    def rotation_3d_in_axis(points, angles, axis=0, return_mat=False, clockwise=False):
        points = np.asarray(points)
        angles = np.asarray(angles)
        batch_free = len(points.shape) == 2
        if batch_free:
            points = points[None, :]

        if isinstance(angles, float) or angles.ndim == 0:
            angles = np.full((points.shape[0],), angles, dtype=angles.dtype)

        rot_sin, rot_cos = np.sin(angles), np.cos(angles)
        ones = np.ones_like(rot_cos)
        zeros = np.zeros_like(rot_cos)

        if points.shape[-1] == 3:
            if axis == 1 or axis == -2:
                rot_mat_T = np.array([
                    [rot_cos, zeros, -rot_sin],
                    [zeros, ones, zeros],
                    [rot_sin, zeros, rot_cos]
                ]).transpose(2, 0, 1)
            elif axis == 2 or axis == -1:
                rot_mat_T = np.array([
                    [rot_cos, rot_sin, zeros],
                    [-rot_sin, rot_cos, zeros],
                    [zeros, zeros, ones]
                ]).transpose(2, 0, 1)
            elif axis == 0 or axis == -3:
                rot_mat_T = np.array([
                    [ones, zeros, zeros],
                    [zeros, rot_cos, rot_sin],
                    [zeros, -rot_sin, rot_cos]
                ]).transpose(2, 0, 1)
            else:
                raise ValueError("Axis out of range.")
        else:
            rot_mat_T = np.array([
                [rot_cos, rot_sin],
                [-rot_sin, rot_cos]
            ]).transpose(2, 0, 1)

        if clockwise:
            rot_mat_T = rot_mat_T.transpose(0, 2, 1)

        points_new = np.einsum('bij,bjk->bik', points, rot_mat_T)

        if batch_free:
            points_new = points_new.squeeze(0)

        if return_mat:
            rot_mat_T = rot_mat_T.transpose(0, 2, 1)
            if batch_free:
                rot_mat_T = rot_mat_T.squeeze(0)
            return points_new, rot_mat_T
        else:
            return points_new

    @staticmethod
    def proj_camera_bbox3d_to_img(corners_3d, input_meta):
        cam2img = copy.deepcopy(input_meta['cam2img'])
        points_3d = corners_3d.reshape(-1, 3)
        if not isinstance(cam2img, np.ndarray):
            cam2img = np.array(cam2img)

        uv_origin = BBox3DTo2DConverter.points_cam2img(points_3d, cam2img)
        uv_origin = np.round(uv_origin)
        imgfov_pts_2d = uv_origin.reshape(-1, 8, 2)

        return imgfov_pts_2d


# Paths
bbox_dir = r"/home/perception/Muhammad_Shazal/update_demo/up/result/onnx_fcos3d-576-1024_txt"  # Adjust this path
output_pixel_dir = r"converted_2d_pixels"  # Directory to save 2D pixel coordinates

# Load intrinsic matrix for CAM_FRONT
with open('camera_intrinsics.json', 'r') as file:
    intrinsic_matrix = json.load(file)

# Hardcode the camera name as "CAM_FRONT"
camera_name = "CAM_FRONT"
cam2img = intrinsic_matrix.get(camera_name, None)

if cam2img is None:
    raise ValueError(f"Camera intrinsic matrix not found for {camera_name}. Check camera_intrinsics.json.")

# Convert to numpy array
cam2img = np.array(cam2img)

# Create output directory if it doesn't exist
if not os.path.exists(output_pixel_dir):
    os.makedirs(output_pixel_dir)

# Process each bounding box file
for bbox_file in os.listdir(bbox_dir):
    if bbox_file.endswith('_bboxes.txt'):
        bbox_path = os.path.join(bbox_dir, bbox_file)

        # Load 3D bounding boxes
        bboxes_3d = np.loadtxt(bbox_path)
        if len(bboxes_3d.shape) == 1:
            bboxes_3d = bboxes_3d.reshape(1, -1)

        # Compute corners of 3D bounding boxes
        corners_3d = BBox3DTo2DConverter.corners(bboxes_3d)

        # Project 3D corners to 2D image plane
        corners_2d = BBox3DTo2DConverter.proj_camera_bbox3d_to_img(corners_3d, {"cam2img": cam2img})

        # Save 2D coordinates to a text file
        output_txt_path = os.path.join(output_pixel_dir, bbox_file.replace('_bboxes.txt', '_2d_pixels.txt'))
        np.savetxt(output_txt_path, corners_2d.reshape(-1, 2), fmt='%.6f')
        print(f"2D coordinates saved to: {output_txt_path}")

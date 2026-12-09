import os
import cv2
import numpy as np

def load_2d_coords(file_path):
    return np.loadtxt(file_path).reshape(-1, 8, 2)

def draw_3d_bboxes_on_image(image, corners_2d):
    """Plot 2D bounding boxes on the image."""
    for box in corners_2d:
        for i in range(4):
            start_point = tuple(map(int, box[i]))
            end_point = tuple(map(int, box[(i + 1) % 4]))
            cv2.line(image, start_point, end_point, color=(255, 0, 0), thickness=2)
            start_point = tuple(map(int, box[i + 4]))
            end_point = tuple(map(int, box[(i + 1) % 4 + 4]))
            cv2.line(image, start_point, end_point, color=(255, 0, 0), thickness=2)
            start_point = tuple(map(int, box[i]))
            end_point = tuple(map(int, box[i + 4]))
            cv2.line(image, start_point, end_point, color=(255, 0, 0), thickness=2)
    return image

def process_all_files(pixel_folder, image_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    for file_name in os.listdir(pixel_folder):
        if file_name.endswith('_2d_pixels.txt'):
            pixel_file_path = os.path.join(pixel_folder, file_name)
            
            image_file_name = file_name.replace('_2d_pixels.txt', '.jpg')
            image_file_path = os.path.join(image_folder, image_file_name)
            output_image_path = os.path.join(output_folder, image_file_name)
            
            if os.path.exists(image_file_path):
                print(f"Processing image: {image_file_path}")
                image = cv2.imread(image_file_path)
                two_d_coords = load_2d_coords(pixel_file_path)
                image_with_boxes = draw_3d_bboxes_on_image(image, two_d_coords)
                
                # Save the resulting image
                cv2.imwrite(output_image_path, image_with_boxes)
                print(f"Overlay image saved to: {output_image_path}")
            else:
                print(f"Image not found: {image_file_path}")

# Paths
pixel_folder = '/home/perception/Muhammad_Shazal/update_demo/up/converted_2d_pixels'
image_folder = '/home/perception/Muhammad_Shazal/update_demo/up/data/nuscenes/samples/CAM_FRONT'
output_folder = '/home/perception/Muhammad_Shazal/update_demo/up/overlay_images'

# Process all files
process_all_files(pixel_folder, image_folder, output_folder)

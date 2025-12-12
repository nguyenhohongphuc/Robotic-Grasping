# pip install ultralytics opencv-python numpy matplotlib

import os
import shutil
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt
import math
import glob
from pathlib import Path
from ultralytics import YOLO
import pandas as pd
from scipy.spatial.transform import Rotation

# Tạo cấu trúc thư mục
base = Path("path/to/your/training_folder")


def TrainModelYolo():
    train_dir = base / "Train"

    #Nếu tồn tại thì xóa cả thư mục Train
    for subdir in [train_dir]:
        if subdir.exists():
            shutil.rmtree(subdir)

    train_img_dir = base / "Train/images"
    train_lbl_dir = base / "Train/labels"

    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(train_lbl_dir, exist_ok=True)

    # Copy file (dùng glob để copy từng file)
    src_img = "path/to/source/images"
    src_lbl = "path/to/source/labels"

    for src in glob.glob(f"{src_img}/*"):
        shutil.copy(src, train_img_dir)
    for src in glob.glob(f"{src_lbl}/*"):
        shutil.copy(src, train_lbl_dir)

    print(f"Đã copy dữ liệu vào {base}")

    # Lấy danh sách ảnh
    image_files = sorted([f for f in train_img_dir.iterdir() if f.suffix in ['.jpg', '.png']])
    print(f"Tìm thấy {len(image_files)} ảnh")

    # Tạo data.yaml
    yaml_path = base / "data.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"""path: {base}
    train: Train/images
    val: Train/images
    nc: 1
    names: ['parcel']
    """)

    # Train model
    model_path = Path("D:/AI Competition/Viettel AI/Task 4/yolo11n-seg.pt") 
    if not model_path.exists():
        print(f"Không tìm thấy model: {model_path}")
        print("Vui lòng copy file yolo11n-seg.pt vào thư mục TrainAI")
        exit()


    model = YOLO(str(model_path))
    model.train(
        data=str(yaml_path),
        epochs=100,
        imgsz=640,
        batch=16,
        project=str(base / "runs"),
        name="parcel_seg",
    )

def PredictModelYolo():
    model = YOLO("D:/nguyen/Vietteo/best.pt")
    model.predict(
        source=Path("D:/nguyen/Vietteo/rgb"),
        imgsz=640,
        save=True,
        save_txt=True,
        project=str("D:/nguyen/Vietteo"),
        name="parcel_test_results",
        conf=0.75,
    )

import numpy as np
import cv2
import os
from pathlib import Path
import pandas as pd
from scipy.spatial.transform import Rotation

class YOLOto3D:
    def __init__(self):
        # Camera intrinsics - Color
        # self.fx_color = 643.90087890625
        # self.fy_color = 643.1365356445312
        # self.cx_color = 650.2113037109375
        # self.cy_color = 355.79559326171875

        # Camera intrinsics - Depth
        self.fx_depth = 650.0616455078125
        self.fy_depth = 650.0616455078125
        self.cx_depth = 649.5928955078125
        self.cy_depth = 360.9415588378906

        # Extrinsics: Depth to Color
        # self.R_d2c = np.array([
        #     [0.9999539256095886, -0.0022607219871133566, 0.009350634366273880],
        #     [0.0023268856946378946, 0.9999461174011230, -0.010150415822863579],
        #     [-0.009333744645118713, 0.010166191682219505, 0.9999048709869385]
        # ])
        self.t_d2c = np.array([0.014850333146750927, 0.00021069944964256138, 0.0012105792993679643])

        # ROI parameters (X, Y, W, H)
        self.roi_x = 560
        self.roi_y = 150
        self.roi_w = 300
        self.roi_h = 330
        # Robot position (right side)
        self.robot_x = 1024  # Giả sử robot ở bên phải ảnh
        self.robot_y = 624

        # Height threshold
        self.height_threshold = 0.005  # 5mm = 0.005m

    def read_yolo_txt(self, txt_path):
        """Đọc file txt YOLO segmentation format"""
        segments = []
        if not os.path.exists(txt_path):
            return segments

        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    # YOLO segmentation format: class x1 y1 x2 y2 x3 y3 ... (normalized)
                    class_id = int(parts[0])

                    # Lấy tất cả tọa độ polygon (x, y pairs)
                    coords = [float(x) for x in parts[1:]]

                    # Chia thành các cặp (x, y)
                    if len(coords) % 2 == 0 and len(coords) >= 6:  # Ít nhất 3 điểm
                        polygon = []
                        for i in range(0, len(coords), 2):
                            polygon.append((coords[i], coords[i+1]))

                        segments.append({
                            'class_id': class_id,
                            'polygon': polygon
                        })
        return segments
    def get_3d_points_from_mask(self, mask, depth_img, num_samples=500):
        """
        Lấy một đám mây điểm 3D (N, 3) từ mask và ảnh depth.
        Sample 'num_samples' điểm để tăng tốc độ.
        """
        y_indices, x_indices = np.where(mask > 0)
        
        if len(x_indices) == 0:
            return None # Trả về None nếu mask rỗng

        # Chọn mẫu (sampling) để tăng tốc
        if len(x_indices) > num_samples:
            sample_indices = np.random.choice(len(x_indices), num_samples, replace=False)
            y_indices = y_indices[sample_indices]
            x_indices = x_indices[sample_indices]
        
        valid_points = []
        for px, py in zip(x_indices, y_indices):
            point = self.get_3d_point_from_depth(int(px), int(py), depth_img)
            if point is not None:
                valid_points.append(point)
        
        if len(valid_points) < 10: # Cần ít nhất 10 điểm 3D hợp lệ
            return None
            
        # === PHẦN SỬA LỖI ===
        points_array = np.array(valid_points)
        
        # Kiểm tra nếu shape là (N, 3, 1) và ép (reshape) về (N, 3)
        if points_array.ndim == 3 and points_array.shape[1:] == (3, 1):
            num_points = points_array.shape[0]
            points_array = points_array.reshape(num_points, 3)
        # === KẾT THÚC SỬA LỖI ===
            
        return points_array
    def segment_to_pixel(self, segment, img_width=1280, img_height=720):
        """Chuyển YOLO segmentation polygon sang pixel coordinates"""
        polygon_px = []

        for x_norm, y_norm in segment['polygon']:
            x_px = int(x_norm * img_width)
            y_px = int(y_norm * img_height)
            polygon_px.append((x_px, y_px))

        # Tính bounding box từ polygon
        x_coords = [p[0] for p in polygon_px]
        y_coords = [p[1] for p in polygon_px]

        x1 = min(x_coords)
        y1 = min(y_coords)
        x2 = max(x_coords)
        y2 = max(y_coords)
        x_center = int((x1 + x2) / 2)
        y_center = int((y1 + y2) / 2)
        # Tạo mask từ polygon
        mask = np.zeros((img_height, img_width), dtype=np.uint8)
        polygon_array = np.array(polygon_px, dtype=np.int32)
        cv2.fillPoly(mask, [polygon_array], 255)
        try:
            # Tính "moments" (các đặc tính hình học) của mask
            M = cv2.moments(mask)

            # Nếu mask có diện tích (M["m00"] > 0)
            if M["m00"] > 0:
                # Tính tọa độ tâm thực sự (centroid)
                x_center = int(M["m10"] / M["m00"])
                y_center = int(M["m01"] / M["m00"])
            else:
                # Nếu mask rỗng, dùng tạm tâm BBox
                x_center = int((x1 + x2) / 2)
                y_center = int((y1 + y2) / 2)
        except Exception as e:
            print(f"Lỗi khi tính toán moments: {e}")
            # Nếu lỗi, dùng tạm tâm BBox
            x_center = int((x1 + x2) / 2)
            y_center = int((y1 + y2) / 2)
        return {
            'polygon': polygon_px,
            'mask': mask,
            'x_center': x_center,
            'y_center': y_center,
            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2
        }

    def is_in_roi(self, x, y):
        """Kiểm tra điểm có nằm trong ROI không"""
        return (self.roi_x - 7 <= x <= self.roi_x + self.roi_w + 7 and
                self.roi_y - 7 <= y <= self.roi_y + self.roi_h + 7)

    def get_3d_point_from_depth(self, x_px, y_px, depth_img):
        """Lấy tọa độ 3D từ depth image"""
        # Lấy giá trị depth (đơn vị: mm thường)
        depth_value = depth_img[y_px, x_px]

        # Nếu depth = 0, invalid
        if depth_value == 0:
            return None

        # Convert depth to meters (giả sử depth image ở đơn vị mm)
        z = depth_value / 1000.0  # mm -> m

        # Backproject từ 2D sang 3D sử dụng depth intrinsics
        x = (x_px - self.cx_depth) * z / self.fx_depth
        y = (y_px - self.cy_depth) * z / self.fy_depth
        return np.array([x, y, z])

    def calculate_orientation(self, points_3d):
        """
        Tính vector pháp tuyến của mặt phẳng gắp TỪ ĐÁM MÂY ĐIỂM 3D.
        """
        # === KIỂM TRA MỚI ===
        # Kiểm tra đầu vào cơ bản
        if points_3d is None or len(points_3d) < 10:
            return np.array([0, 0, 1]) # Giả sử hướng vào là +Z
            
        # Kiểm tra hình dạng (shape)
        if points_3d.ndim != 2 or points_3d.shape[1] != 3:
            print(f"Lỗi Shape: points_3d có shape {points_3d.shape}, nhưng mong đợi là (N, 3).")
            print("Vui lòng kiểm tra lại hàm get_3d_point_from_depth() có trả về np.array([x, y, z]) không.")
            return np.array([0, 0, 1]) # Trả về mặc định
        # === KẾT THÚC KIỂM TRA MỚI ===

        # Fit plane sử dụng SVD
        try:
            centroid = np.mean(points_3d, axis=0)
            centered = points_3d - centroid
            
            # centered đã là (N, 3)
            _, _, vh = np.linalg.svd(centered)
            
        except np.linalg.LinAlgError:
            print("Lỗi SVD, trả về normal mặc định.")
            return np.array([0, 0, 1])
        
        # Vector pháp tuyến là hàng cuối cùng của vh
        # vh có shape (3, 3), vh[2] sẽ có shape (3,)
        z_axis = vh[2]

        # Đảm bảo vector hướng vào phía vật thể (theo yêu cầu đề bài)
        # Hướng vào vật thể (xa camera) là +Z
        if z_axis[2] < 0:
            z_axis = -z_axis
            
        z_axis = z_axis / np.linalg.norm(z_axis)
        return z_axis
    def select_topmost_parcel(self, parcels):
        """Chọn bưu kiện trên cùng theo quy tắc"""
        if not parcels:
            return None
        if(len(parcels)==1):
            return parcels[0]
        # Lọc parcels trong ROI
        roi_parcels = [p for p in parcels if p['in_roi']]
        print(len(roi_parcels))

        if not roi_parcels:
            return None

        # Tìm Z cao nhất (gần camera nhất - giá trị Z nhỏ nhất trong coordinate camera)
        # Lưu ý: Trong hệ tọa độ camera, Z dương là xa camera, Z nhỏ là gần camera
        min_z = min([p['z'] for p in roi_parcels])

        # Lọc các bưu kiện có độ cao tương đương (chênh lệch < 5mm)
        top_parcels = [p for p in roi_parcels
                       if abs(p['z'] - min_z) < self.height_threshold]

        # Nếu nhiều bưu kiện cùng độ cao, chọn vật xa robot hơn
        # Robot ở bên phải (pixel x = 1280), nên chọn vật có pixel_x nhỏ hơn (xa robot)
        if not top_parcels:
            return None

        # === LOGIC GỠ HÒA MỚI: TÍNH KHOẢNG CÁCH XA NHẤT ===
        
        def calculate_pixel_distance_to_robot(parcel):
            """Hàm nội bộ để tính khoảng cách bình phương từ parcel đến robot."""
            # Cần đảm bảo 'pixel_x' và 'pixel_y' đã được thêm 
            # từ hàm process_image
            px = parcel.get('pixel_x')
            py = parcel.get('pixel_y')
            
            if px is None or py is None:
                print("Cảnh báo: Thiếu pixel_x/pixel_y để tính khoảng cách gỡ hòa.")
                return 0 # Trả về 0 để bị xếp cuối
            dist_sq = (px - self.robot_x)**2 + (py - self.robot_y)**2
            return dist_sq

        # Sắp xếp các bưu kiện:
        # 'reverse=True' nghĩa là cái có 'dist_sq' LỚN NHẤT (xa nhất)
        # sẽ được đưa lên đầu danh sách (vị trí [0]).
        top_parcels.sort(key=calculate_pixel_distance_to_robot, reverse=True)

        # Trả về bưu kiện xa robot nhất
        return top_parcels[0]

    def process_image(self, txt_path, depth_path=None, ply_path=None, rgb_path=None):
        """Xử lý một ảnh để tạo thông tin 3D từ segmentation"""
        segments = self.read_yolo_txt(txt_path)
        if not segments:
            return None

        depth_img = None
        if depth_path and os.path.exists(depth_path):
            depth_img = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        
        # Bắt buộc phải có ảnh depth
        if depth_img is None:
            print(f"  Cảnh báo: Không thể đọc depth image {depth_path}, bỏ qua ảnh.")
            return None

        parcels = []

        for segment in segments:
            # Chuyển sang pixel coordinates và tạo mask
            segment_pixels = self.segment_to_pixel(segment)

            # Lấy tâm 2D (vẫn cần cho ROI và gỡ hòa)
            x_center_2d = segment_pixels['x_center']
            y_center_2d = segment_pixels['y_center']
            in_roi = self.is_in_roi(x_center_2d, y_center_2d)

            # === PHẦN THAY ĐỔI CỐT LÕI ===
            
            # 1. Lấy đám mây điểm 3D từ mask
            mask = segment_pixels['mask']
            points_3d_array = self.get_3d_points_from_mask(mask, depth_img, num_samples=500)
            
            if points_3d_array is None:
                # Không có đủ điểm 3D hợp lệ cho bưu kiện này
                continue

            # 2. Tính tâm 3D (ĐÚNG YÊU CẦU CỦA BẠN)
            # Lấy trung bình của tất cả các điểm (x, y, z)
            center_3d = np.mean(points_3d_array, axis=0)
            
            # 3. Tính orientation (sử dụng lại đám mây điểm 3D)
            normal = self.calculate_orientation(points_3d_array)

            # === KẾT THÚC PHẦN THAY ĐỔI ===

            center_3d = center_3d.flatten()
            parcels.append({
                'x': center_3d[0],
                'y': center_3d[1],
                'z': center_3d[2],
                'Rx': normal[0],
                'Ry': normal[1],
                'Rz': normal[2],
                'in_roi': in_roi,
                'pixel_x': x_center_2d, # Lưu lại để so sánh khoảng cách với robot
                'pixel_y': y_center_2d
            })

        # Chọn bưu kiện trên cùng
        topmost = self.select_topmost_parcel(parcels)
        return topmost



    def process_dataset(self, txt_dir, depth_dir=None, rgb_dir=None, output_csv='Submission_3D.csv'):
        """Xử lý toàn bộ dataset"""
        results = []

        # Lấy danh sách tất cả file txt
        txt_files = sorted(Path(txt_dir).glob('*.txt'))

        print(f"Tìm thấy {len(txt_files)} file txt")

        for txt_file in txt_files:
            # Tên file gốc
            file_id = txt_file.name[:4]
            # ==================================================================

            # Kiểm tra xem file_id có hợp lệ không (phải có 4 ký tự)
            if not file_id or len(file_id) != 4:
                print(f"Bỏ qua file có tên không hợp lệ: {txt_file.name}")
                continue
            
            # Sử dụng file_id mới
            print(f"Đang xử lý: {txt_file.name} -> image {file_id}")

            # Tìm file depth/ply tương ứng dựa trên số thứ tự
            depth_path = None
            ply_path = None

            if depth_dir:
                # Thử các định dạng có thể: 0000.png, 0000_depth.png, etc.
                possible_depth_names = [
                    f"{file_id}.png",
                    f"{file_id}_depth.png",
                    f"depth_{file_id}.png"
                ]
                for name in possible_depth_names:
                    test_path = os.path.join(depth_dir, name)
                    if os.path.exists(test_path):
                        depth_path = test_path
                        print(f"  ✓ Tìm thấy depth: {name}")
                        break

                if not depth_path:
                    print(f"  ✗ Không tìm thấy depth cho {file_id}")

            # Xử lý ảnh
            result = self.process_image(str(txt_file), depth_path)

            # Tên file output (dùng số gốc)
            output_filename = f"image_{file_id}.png"

            if result:
                results.append({
                    'image_filename': output_filename,
                    'x': round(result['x'], 3),  # <-- Làm tròn 3 chữ số
                    'y': round(result['y'], 3),  # <-- Làm tròn 3 chữ số
                    'z': round(result['z'], 3),  # <-- Làm tròn 3 chữ số
                    'Rx': round(result['Rx'], 4), # <-- Làm tròn 4 chữ số
                    'Ry': round(result['Ry'], 4), # <-- Làm tròn 4 chữ số
                    'Rz': round(result['Rz'], 4)  # <-- Làm tròn 4 chữ số
                })
                print(f"  ✓ Hoàn thành: x={result['x']:.3f}, y={result['y']:.3f}, z={result['z']:.3f}")
            else:
                # Nếu không tìm thấy, thêm giá trị mặc định
                results.append({
                    'image_filename': output_filename,
                    'x': 0.0,
                    'y': 0.0,
                    'z': 0.0,
                    'Rx': 0.0,
                    'Ry': 0.0,
                    'Rz': 0.0
                })
                print(f"  ✗ Không tìm thấy bưu kiện hợp lệ")

        # Tạo DataFrame và lưu CSV
        df = pd.DataFrame(results)
        df.to_csv(output_csv, index=False)
        print(f"\n{'='*50}")
        print(f"✓ Đã lưu kết quả vào {output_csv}")
        print(f"✓ Tổng số ảnh xử lý: {len(results)}")
        print(f"{'='*50}")

        return df

if __name__ == "__main__":
    # TrainModelYolo()
    PredictModelYolo()

    converter = YOLOto3D()

    # Đường dẫn đến các thư mục
    txt_dir = "path/to/parcel_test_results/labels"                      # Thư mục chứa file txt từ YOLO
    depth_dir = "path/to/depth_images"                                    # Thư mục chứa depth images
    
    # Xử lý dataset
    df = converter.process_dataset(
        txt_dir=txt_dir,
        depth_dir=depth_dir,
        output_csv='Submission_3D.csv'
    )
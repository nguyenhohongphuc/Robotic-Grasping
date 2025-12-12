# Parcel-3D-Localization 📦🤖

A computer vision solution for the **Viettel AI Competition (Task 4)**. This project utilizes **YOLOv11** for semantic segmentation combined with **RGB-D** image processing to determine the precise 3D coordinates ($x, y, z$) and grasping orientation ($Rx, Ry, Rz$) of parcels for a Robot Arm.

## 🚀 Key Features

* **YOLO Training Pipeline:** Automated script to prepare directory structures and train the segmentation model (`yolo11n-seg`).
* **2D to 3D Conversion:** Calculates real-world coordinates (World Coordinates) from 2D pixels and the Depth Map.
* **Noise Filtering & Smart Logic:**
    * **ROI Filtering:** Processes objects strictly within the robot's workspace boundaries.
    * **Top-most Selection:** Prioritizes the parcel located at the highest position (based on Z-height).
    * **Heuristic Tie-breaking:** When parcels are stacked or at similar heights, the algorithm automatically selects the parcel furthest from the Robot base to ensure safe grasping.
* **Orientation Estimation:** Uses Singular Value Decomposition (SVD) on the 3D point cloud to calculate the surface normal vector for grasping.

## 🛠️ Tech Stack

* **Language:** Python 3.8+
* **Core AI:** Ultralytics YOLOv11
* **Image Processing & Math:** OpenCV, NumPy, SciPy (Spatial Transformations)
* **Data Handling:** Pandas

## 📂 Project Structure

**Note:** This repository contains **Source Code Only** to comply with the competition's data privacy regulations.

```text
Parcel-3D-Localization/
├── task3.py            # Main script (Training, Inference, 3D Processing)
├── requirements.txt    # Python dependencies
├── README.md           # Documentation (This file)
├── .gitignore          # Configuration to ignore datasets & model weights
└── (User must manually add data folders as instructed below)
```

## ⚙️ Installation & Data Setup

### 1. Clone and Install Dependencies

```bash
git clone [https://github.com/nguyenhohongphuc/Parcel-3D-Localization.git](https://github.com/nguyenhohongphuc/Parcel-3D-Localization.git)
cd Parcel-3D-Localization
pip install -r requirements.txt
```

### 2. Data Structure (IMPORTANT)

Due to competition copyright rules, training data and trained models are not included in this repository. You must prepare the data on your local machine:

1. Copy the dataset provided by the organizers to your local computer.
2. Open `task3.py`.
3. Locate and edit the path variables (lines 15-20 and inside `PredictModelYolo`) to point to your local data directories:

```python

# Example configuration in task3.py
base = Path("D:/Path/To/Your/TrainAI")           # Training output directory
src_img = "D:/Path/To/Your/Data Label/images"    # Source images
src_lbl = "D:/Path/To/Your/Data Label/labels"    # Source labels
depth_dir = "D:/Path/To/Your/depth"              # Depth images for 3D step
```

## 💻 Usage

### Step 1: Train the Model

To start training the YOLO model, uncomment `TrainModelYolo()` in the `__main__` block of `task3.py`:

```python

if __name__ == "__main__":
    TrainModelYolo() 
    # PredictModelYolo() ...
```

Then run the script:

```bash
python task3.py
```

### Step 2: Prediction & 3D Export

Once you have the trained model (or if you already have the `best.pt` weights), switch to prediction mode by uncommenting the lower section in `__main__`:

```python

if __name__ == "__main__":
    # TrainModelYolo()
    PredictModelYolo() # Run YOLO inference
    
    converter = YOLOto3D()
    # Ensure txt_dir and depth_dir paths are correct
    df = converter.process_dataset(...)
```

The final 3D coordinates will be exported to `Submission_3D.csv`.

## 👥 Contributors
* Nguyen Ho Quang Khai ([@Cocobaut](https://github.com/Cocobaut))
* Ho Hong Phuc Nguyen ([@nguyenhohongphuc](https://github.com/nguyenhohongphuc))
* Nguyen Tien Minh ([@jackntm](https://github.com/jackntm))

## 📝 License


This project is licensed under the [MIT License](LICENSE).


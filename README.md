深度学习框架目标检测算法yolov8模型训练建筑工地移动目标工地工程车辆数据集 识别检测挖掘机装载机吊车起重机进行检测识别
@[toc]
示例文字代码，仅供参考。
工地工程车检测 数据集   工地重型车辆数据集
yolo格式标注5000张![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3fa7607a7006408da20580cc5554e6ba.png)
标注
7个类别（推土机、挖掘机、平地机、装载机、起重机、压路机、卸货卡车）

用于识别工地上的重型车辆。7类别的车辆（推土机、挖掘机、平地机、装载机、起重机、压路机、卸货卡车）
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c34c9fb722ba4fe891d46f62c46d6257.png)

### 1. 数据集预处理

首先同学，你需要划分数据集  划分成训练集、验证集和测试集。通常的比例是80%的训练集，10%的验证集和10%的测试集。

```python
import os
import random
import shutil

# 定义原始数据集路径和目标路径
dataset_path = 'path/to/your/dataset'
train_path = 'path/to/train'
val_path = 'path/to/val'
test_path = 'path/to/test'

# 创建目录
os.makedirs(train_path, exist_ok=True)
os.makedirs(val_path, exist_ok=True)
os.makedirs(test_path, exist_ok=True)

# 遍历类别文件夹并分割数据集
for category in ['bulldozer', 'excavator', 'motor_grader', 'loader', 'crane', 'roller', 'dump_truck']:
    images = os.listdir(os.path.join(dataset_path, category))
    random.shuffle(images)
    
    # 计算每个集合的数量
    total = len(images)
    train_size = int(0.8 * total)
    val_size = int(0.1 * total)
    
    for i, image in enumerate(images):
        src = os.path.join(dataset_path, category, image)
        if i < train_size:
            dst = os.path.join(train_path, category)
        elif i < train_size + val_size:
            dst = os.path.join(val_path, category)
        else:
            dst = os.path.join(test_path, category)
        
        os.makedirs(dst, exist_ok=True)
        shutil.copy(src, dst)
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ce1601b51a444e66a512a01102a255b8.png)

### 2. 模型训练

使用YOLOv8或者其他适合的目标检测模型进行训练。下面是一个简单的示例代码片段，展示如何使用YOLOv8进行训练。

```python
from ultralytics import YOLO

# 加载预训练模型或者创建新模型
model = YOLO('yolov8n.yaml')  # 使用YOLOv8 nano配置作为起点

# 开始训练
results = model.train(data='path/to/your/data.yaml', epochs=100, imgsz=640)
```

确保`data.yaml`文件中包含了正确的路径指向你的训练、验证和测试集以及类别信息。


工地重型车辆目标检测数据集**， 5000 张图片、7 个类别，并且是 YOLO 格式标注。如何使用 **YOLOv8（Ultralytics）框架** 对这套数据集进行训练和推理。

---

## 

YOLO 要求数据集的目录结构如下：

```
construction_vehicles/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

- `images/train/`：训练集图像
- `labels/train/`：训练集对应的 `.txt` 标注文件
- 同理 `val/` 和 `test/`
- 每张图片应有一个同名的 `.txt` 文件，格式为：`class_id center_x center_y width height`，归一化到 [0,1]

---

## 创建 `data.yaml` 文件

在项目根目录下创建 `data.yaml` 文件：

```yaml
train: ./construction_vehicles/images/train
val: ./construction_vehicles/images/val
test: ./construction_vehicles/images/test

nc: 7
names: ['bulldozer', 'excavator', 'motor_grader', 'loader', 'crane', 'roller', 'dump_truck']
```

---

## 🛠️ 安装环境依赖

```bash
pip install ultralytics opencv-python matplotlib numpy
```

---

## 🧪 模型训练代码（YOLOv8）

以下是一个完整的 Python 训练脚本示例：

```python
from ultralytics import YOLO

# 加载预训练模型或从头开始训练
model = YOLO('yolov8s.pt')  # 可选 yolov8n / s / m / l / x

# 开始训练
results = model.train(
    data='data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='construction_vehicle_train',
    project='runs/construction',
    exist_ok=True,
    device=0 if torch.cuda.is_available() else 'cpu'
)

# 保存最佳权重
best_weights_path = model.save('weights/best_construction_vehicle.pt')
print(f"Best weights saved to {best_weights_path}")
```

---

## 🔍 验证模型性能

训练完成后，可以对验证集进行评估：

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('weights/best_construction_vehicle.pt')

# 在验证集上评估
metrics = model.val()

# 打印关键指标
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"Recall: {metrics.box.recall.mean():.4f}")
print(f"Precision: {metrics.box.precision.mean():.4f}")
```

---

## 🚀 单图推理 + 结果可视化

```python
from ultralytics import YOLO
import cv2

def detect_and_show(image_path):
    model = YOLO('weights/best_construction_vehicle.pt')
    results = model.predict(source=image_path, conf=0.25)

    for result in results:
        im_array = result.plot()
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
        cv2.imshow("Detection Result", im)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

detect_and_show('path/to/test_image.jpg')
```

---

## 📦 批量推理并保存结果

```python
from ultralytics import YOLO

model = YOLO('weights/best_construction_vehicle.pt')

# 推理并保存结果
model.predict(
    source='./construction_vehicles/images/val',
    save=True,
    project='runs/predictions',
    name='val_results',
    conf=0.25
)
```

---

## 🧩 构建 GUI 或 Web 应用

### ✅ GUI 系统（PyQt5 示例）
你可以使用 PyQt5 构建一个图形界面上传图片进行检测。

### ✅ Web 系统（Flask API 示例）

```python
from flask import Flask, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import io
import base64

app = Flask(__name__)
model = YOLO('weights/best_construction_vehicle.pt')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    img_bytes = file.read()
    img = Image.open(io.BytesIO(img_bytes))
    
    results = model.predict(source=img, conf=0.25)
    for result in results:
        im_array = result.plot()
        im = Image.fromarray(cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB))
        
        img_byte_arr = io.BytesIO()
        im.save(img_byte_arr, format='PNG')
        return jsonify({"result": base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
```

---



---





from ultralytics import YOLO

import time
# Load a COCO-pretrained YOLOv5n model
model = YOLO("yolov5n.pt")

# Display model information (optional)
model.info()

# Train the model on the COCO8 example dataset for 100 epochs
results = model.train(data="data.yaml",
                      epochs=1,
                      imgsz=640,
                      device=[0,],
                      workers=0,
                      batch=4,
                      cache=True)  # 开始训练
time.sleep(10) # 睡眠10s，主要是用于服务器多次训练的过程中使用
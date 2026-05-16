from ultralytics import YOLO
import time
# Load a COCO-pretrained YOLO11n model
model = YOLO("yolo11n.pt")
# Train the model on the COCO8 example dataset for 60 epochs
results = model.train(data='mhbsb.yaml',
                      epochs=1,
                      imgsz=640,
                      device=[0,],
                      workers=0,
                      batch=4,
                      cache=True)  # 开始训练
time.sleep(10) # 睡眠10s，主要是用于服务器多次训练的过程中使用
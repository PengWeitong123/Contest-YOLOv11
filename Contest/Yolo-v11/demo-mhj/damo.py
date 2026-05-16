from ultralytics import YOLO

# Load a model
model = YOLO("yolo11n.pt")  # load an official model
model = YOLO("./runs/detect2.0/train22/weights/best.pt")  # load a custom model

# Predict with the model
results = model("001.jpg")  # predict on an image
from ultralytics import YOLO

# Load a pretrained YOLO model (recommended for training)
#model = YOLO(r"C:/Users/22279/Desktop/大三/Contest/Yolo-v11/demo-mhj/Yumi/runs/detect/train7/weights/best.pt")

# Evaluate the model's performance on the validation set
#results = model.val()
pt_model_path = "C:/Users/22279/Desktop/大三/Contest/Yolo-v11/demo-mhj/Yumi/runs/detect/train7/weights/best.pt"  # 输入模型路径
onnx_output_path = "yolov5mhj.onnx"  # 输出模型路径
input_size = (640, 640)  # 模型输入尺寸 (H, W)
# Export the model to ONNX format
#success = model.export(format="onnx")
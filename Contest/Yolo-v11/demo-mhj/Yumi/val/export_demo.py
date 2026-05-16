import torch
import torch.nn
import onnx
model = torch.load('C:/Users/22279/Desktop/大三/Contest/Yolo-v11/demo-mhj/Yumi/yolov5nu.pt')
model.eval()

input_names = ['input']
output_names = ['output']

x = torch.randn(1, 3, 320, 320, requires_grad=True)

torch.onnx.export(model, x, 'best.onnx', input_names=input_names, output_names=output_names, verbose='True')
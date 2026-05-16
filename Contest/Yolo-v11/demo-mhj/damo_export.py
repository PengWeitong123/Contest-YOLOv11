"""

import torch
from models.experimental import attempt_load  # YOLOv11的模型加载函数


def convert_yolov11_pt_to_onnx(pt_path, onnx_path, imgsz=(640, 640), device='cpu'):

    将YOLOv11的PyTorch模型(.pt)转换为ONNX格式

    参数:
        pt_path: 输入的.pt模型路径
        onnx_path: 输出的.onnx模型路径
        imgsz: 模型输入尺寸 (高度, 宽度)
        device: 运行设备 ('cpu' 或 'cuda')



    convert_yolov11_pt_to_onnx(
        pt_path='best.pt',
        onnx_path='converted_model.onnx',
        imgsz=(640, 640),  # 与训练尺寸匹配
        device='cuda'  # 使用GPU加速转换
    )
    # 加载训练好的模型
    model = attempt_load(pt_path, device=device)
    model.eval()  # 设置为评估模式

    # 创建示例输入张量
    dummy_input = torch.randn(1, 3, *imgsz).to(device)

    # 定义输入输出名称
    input_names = ["images"]
    output_names = ["output"]

    # 导出ONNX模型
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        verbose=False,
        opset_version=12,  # ONNX算子集版本
        training=torch.onnx.TrainingMode.EVAL,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=None  # 静态尺寸
    )

    print(f"[✅] 转换成功! ONNX模型已保存至: {onnx_path}")


if __name__ == "__main__":
    # ======== 配置参数 ========
    pt_model_path = "yolov11.pt"  # 输入模型路径
    onnx_output_path = "yolov11.onnx"  # 输出模型路径
    input_size = (640, 640)  # 模型输入尺寸 (H, W)
    device = "cuda" if torch.cuda.is_available() else "cpu"  # 自动选择设备

    # ======== 执行转换 ========
    convert_yolov11_pt_to_onnx(
        pt_path=pt_model_path,
        onnx_path=onnx_output_path,
        imgsz=input_size,
        device=device
    )
"""

import torch
from models.experimental import attempt_load  # YOLOv11的模型加载函数


def convert_yolov11_pt_to_onnx(pt_path, onnx_path, imgsz=(640, 640), device='cpu'):
    """
    将YOLOv11的PyTorch模型(.pt)转换为ONNX格式

    参数:
        pt_path: 输入的.pt模型路径
        onnx_path: 输出的.onnx模型路径
        imgsz: 模型输入尺寸 (高度, 宽度)
        device: 运行设备 ('cpu' 或 'cuda')
    """
    # 加载训练好的模型
    model = attempt_load(pt_path, device=device)
    model.eval()  # 设置为评估模式

    # 创建示例输入张量
    dummy_input = torch.randn(1, 3, *imgsz).to(device)

    # 定义输入输出名称
    input_names = ["images"]
    output_names = ["output"]

    # 导出ONNX模型
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        verbose=False,
        opset_version=12,  # ONNX算子集版本
        training=torch.onnx.TrainingMode.EVAL,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=None  # 静态尺寸
    )

    print(f"[✅] 转换成功! ONNX模型已保存至: {onnx_path}")


if __name__ == "__main__":
    # ======== 配置参数 ========
    pt_model_path = "C:/Users/22279/Desktop/大三/Contest/Yolo-v11/demo-mhj/Yumi/runs/detect/train7/weights/best.pt"  # 输入模型路径
    onnx_output_path = "yolov5mhj.onnx"  # 输出模型路径
    input_size = (640, 640)  # 模型输入尺寸 (H, W)
    device = "cuda" if torch.cuda.is_available() else "cpu"  # 自动选择设备

    # ======== 执行转换 ========
    convert_yolov11_pt_to_onnx(
        pt_path=pt_model_path,
        onnx_path=onnx_output_path,
        imgsz=input_size,
        device=device
    )
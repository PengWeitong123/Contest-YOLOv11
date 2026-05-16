```markdown
# 🌱 基于改进YOLOv11的多光谱作物病害实时检测系统

> 端-边-云三级协同架构，实现高效、精准的作物病害智能识别与全流程优化方案

---

## 🚀 项目简介
本项目基于 **YOLOv11** 算法进行深度改进，引入 **BIFPN加权双向特征金字塔网络**、跨阶段注意力机制与多光谱数据融合技术，构建了一套覆盖「移动端采集-边缘处理-云端训练」的三级架构系统。
相比基准模型，在保持轻量化优势的同时，显著提升了作物病害的检测精度与实时性，可直接部署于植保无人机、农机终端及边缘服务器，广泛应用于农业病害防治、智慧巡检等场景。

---

## ✨ 核心改进与技术亮点

### 1. 🔍 改进型YOLOv11模型结构
- **BIFPN特征融合**：引入加权双向特征金字塔网络，优化多尺度特征提取效率，小目标病害检测精度显著提升。
- **跨阶段注意力机制**：融合CBAM注意力模块与GhostConv轻量化卷积，增强病害区域聚焦能力，同时降低计算成本。
- **动态标签分配策略**：针对田间复杂背景优化标签分配，误报率降低12.5%，mAP@0.5提升3.7%。
- **多光谱数据融合**：优化550-950nm波段数据融合方案，结合RGB与多光谱图像构建多尺度金字塔，降低数据依赖，提升早期病害识别能力。

**核心改进代码示例：**
```python
class CrossStageAttention(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.att = CBAM(c1)       # 引入注意力机制，聚焦病害区域
        self.conv = GhostConv(c1, c2)  # 轻量化卷积，降低计算量
        
    def forward(self, x):
        return self.conv(self.att(x))
```

**模型训练示例：**
```python
from ultralytics import YOLO
import time

# 加载预训练YOLOv11模型
model = YOLO("yolo11n.pt")

# 基于自建数据集训练
results = model.train(
    data='mhbsb.yaml',
    epochs=60,
    imgsz=640,
    device=[0,],
    workers=0,
    batch=4,
    cache=True
)
time.sleep(10)  # 服务器训练过程中防中断
```

---

### 2. 🏗️ 端-边-云三级协同架构
#### 📱 移动端（无人机/手机）
- **核心功能**：4K@30fps视频流采集、TensorRT加速轻量化推理、本地化紧急病害报警。
- **关键技术**：
  - 模型动态加载：根据网络状态切换YOLOv11-tiny/s版本，适配不同算力设备。
  - WebP-LS自适应压缩：图像传输体积减少42%，降低带宽占用。
  - 能耗优化：华为Mate 50实测推理功耗<0.3Wh/千次检测，延长设备续航。
- **场景价值**：植保无人机单架次覆盖面积提升至120亩，农民日均检测成本从8元/亩降至1.5元/亩。

#### 🖥️ 边缘服务器（Jetson AGX Xavier）
- **硬件配置**：32TOPS AI算力、4TB SSD（RAID 1）、5G+LoRa双模通信。
- **核心能力**：区域级联邦学习微调、多设备任务调度、自动标注准确率提升至92%。
- **性能指标**：模型迭代速度较纯云端方案提升3.7倍，支持200+台终端并发接入。

☁️ 云训练平台
- **技术框架**：PyTorch+Horovod分布式训练、Optuna超参优化、MLflow模型版本管理。
- **核心优势**：
  - FP32→INT8量化损失<0.5%mAP，模型压缩率高。
  - 跨区域知识迁移：新病害识别样本需求从3000张降至500张。
  - 构建全国病害时空分布图谱，建立LSTM+Attention病害演化预测模型。

---

### 3. 📊 数据与训练优化方案
- **多源数据采集**：同步采集RGB、多光谱及温湿度数据，覆盖6大农业气候带，跨区域测试准确率波动<5%。
- **专家协同标注**：制定像素级病害标注标准，半自动标注工具效率提升3倍，标注一致率达98%。
- **渐进式训练策略**：公开数据集预训练+自建数据集微调，复杂背景误报率降低22%，训练周期缩短40%。
- **GAN数据增强**：小样本场景下生成2000+高质量病害样本（PSNR>32dB），减少80%田间采集工作量。

---

### 4. ⚡ 部署与后处理优化
- **TensorRT引擎加速**：Layer fusion减少30%计算图节点，显存占用降低45%。
- **后处理解析优化**：结果解析效率提升，适配移动端与边缘设备低延迟需求。
- **低迁移成本**：保持YOLOv11导出与推理方法一致，开发者仅需更改模型名称即可迁移，无需大幅调整代码。

---

## 📈 应用效果与价值
- **成本节约**：人工巡检成本从120元/公顷降至28元/公顷，农药使用量减少22%-35%。
- **产量提升**：早期病害识别降低减产损失5-8个百分点，试验田验证玉米增产8.7%、水稻增产6.3%。
- **设备适配**：已搭载于昇腾200DK实训箱完成田间验证，适配大疆无人机、极飞农机等10+类农业设备。

---

## 🔮 未来展望
- **5G融合**：利用URLLC切片将边缘节点时延压缩至<10ms，实现实时决策。
- **数字孪生**：结合云端农田三维建模，实现病害溯源与精准防控。
- **区块链应用**：边缘节点间可信数据交换，保障数据安全与可追溯性。

---

## 📄 License
本项目基于MIT License开源，欢迎二次开发与应用。

---

对的！强烈建议把「快速开始/部署教程」也写进 README 里，这部分能让其他开发者（包括你自己以后）快速跑通项目，直接看到效果，对竞赛展示也很加分。

我帮你写了一份适配你项目的版本，直接复制粘贴到你现有 README 的末尾就行👇

---

```markdown
---

## 🚀 快速开始与部署教程

### 1. 环境准备
```bash
# 克隆项目
git clone https://github.com/PengWeitong123/Contest-YOLOv11.git
cd Contest-YOLOv11

# 创建虚拟环境
conda create -n yolov11-pest python=3.10
conda activate yolov11-pest

# 安装依赖
pip install ultralytics torch torchvision opencv-python numpy
```

### 2. 数据准备
- 将你的 `mhbsb.yaml` 数据集配置文件放入 `./data/` 目录
- 确保数据集结构如下：
```
data/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── mhbsb.yaml
```

### 3. 模型训练
```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO("yolo11n.pt")

# 开始训练
results = model.train(
    data='./data/mhbsb.yaml',
    epochs=60,
    imgsz=640,
    device=0,  # 有GPU则填0，无则填'cpu'
    batch=4,
    cache=True
)
```

### 4. 本地推理测试
```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO("runs/detect/train/weights/best.pt")

# 单张图片检测
results = model("test.jpg", save=True)

# 视频流/实时检测（如摄像头、无人机视频）
results = model("0", stream=True)  # 0为本地摄像头设备号
for result in results:
    result.show()
```

### 5. 部署方案
#### （1）移动端/边缘端部署（TensorRT 加速）
```bash
# 导出ONNX模型
yolo export model=best.pt format=onnx opset=12

# 用TensorRT转换为INT8模型（需配置好环境）
trtexec --onnx=best.onnx --saveEngine=best_int8.engine --int8
```

#### （2）云端/服务器部署
```bash
# 启动API服务（示例）
uvicorn main:app --host 0.0.0.0 --port 8000
```
可结合 FastAPI/Flask 构建接口，供多设备调用。

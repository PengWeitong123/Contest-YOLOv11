from tkinter import *
from tkinter import filedialog
from PIL import Image, ImageTk
from ultralytics import YOLO
from tkinter import messagebox  # 新增消息提示模块
import os
import json
from datetime import datetime
from tkinter import messagebox
from pathlib import Path
import cv2

class YOLO_GUI:
    def __init__(self, master):
        self.master = master
        master.title("YOLO 目标检测器")
        master.geometry("1000x800")

        # 初始化模型（默认加载官方模型）
        self.model = YOLO("yolo11n.pt")
        self.current_model = "官方模型 (yolo11n.pt)"

        self.config_path = Path.home() / ".yolo_gui_config.json"
        self.load_config()
        # 创建界面组件
        self.create_widgets()

    def create_widgets(self):
        # 控制面板
        control_frame = Frame(self.master, padx=10, pady=10)
        control_frame.pack(fill=X)

        # 模型选择按钮
        model_btn = Button(control_frame, text="切换模型", command=self.switch_model)
        model_btn.pack(side=LEFT, padx=5)
        self.model_label = Label(control_frame, text=f"当前模型: {self.current_model}")
        self.model_label.pack(side=LEFT, padx=10)

        # 图片选择区域
        upload_frame = Frame(self.master, padx=10, pady=10, bg="#f0f0f0")
        upload_frame.pack(fill=BOTH, expand=True)

        # 图片显示容器（左右并排布局）
        self.image_container = Frame(upload_frame)
        self.image_container.pack(fill=BOTH, expand=True)

        # 原始图片显示
        self.original_panel = Label(self.image_container, text="请选择或拖入图片",
                                   relief="groove", bg="white")
        self.original_panel.pack(side=LEFT, padx=10, pady=10,
                                fill=BOTH, expand=True)

        # 检测结果展示
        self.result_panel = Label(self.image_container, text="检测结果将显示在这里",
                                 relief="groove", bg="white")
        self.result_panel.pack(side=RIGHT, padx=10, pady=10,
                              fill=BOTH, expand=True)

        # 操作按钮
        btn_frame = Frame(self.master, pady=10)
        btn_frame.pack()

        Button(btn_frame, text="选择图片", command=self.load_image,
              width=15).pack(side=LEFT, padx=5)
        Button(btn_frame, text="运行检测", command=self.run_detection,
              width=15, bg="#4CAF50", fg="white").pack(side=LEFT, padx=5)

        save_frame = Frame(self.master, padx=10, pady=5)
        save_frame.pack(fill=X, before=self.image_container)

        # 路径选择按钮
        Button(save_frame, text="设置保存路径",
               command=self.set_save_dir).pack(side=LEFT, padx=5)

        # 当前路径显示
        self.save_path_label = Label(save_frame, text=f"保存到: {self.save_dir}",
                                     fg="blue", cursor="hand2")
        self.save_path_label.pack(side=LEFT, padx=10)
        self.save_path_label.bind("<Button-1>", self.open_save_dir)

        # 文件名格式选项
        self.auto_naming = BooleanVar(value=self.config.get("auto_naming", True))
        Checkbutton(save_frame, text="自动命名", variable=self.auto_naming,
                    command=self.toggle_filename).pack(side=LEFT, padx=10)

        # 自定义文件名输入
        self.filename_entry = Entry(save_frame, width=25,
                                    state="disabled" if self.auto_naming.get() else "normal")
        self.filename_entry.pack(side=LEFT)
        self.filename_entry.insert(0, self.config.get("custom_name", "detection_result"))


    def set_save_dir(self):
        """修复：确保新目录被创建"""
        new_dir = filedialog.askdirectory(
            title="选择结果保存目录",
            initialdir=self.save_dir if Path(self.save_dir).exists() else None
        )
        if new_dir:
            self.save_dir = new_dir
            # 新增目录创建保障
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)
            self.save_path_label.config(text=f"保存到: {self.save_dir}")
            self.save_config()

    def toggle_filename(self):
        """切换自动命名功能"""
        if self.auto_naming.get():
            self.filename_entry.config(state="disabled")
        else:
            self.filename_entry.config(state="normal")
        self.save_config()


    def generate_filename(self):
        """修复：处理用户输入的文件扩展名"""
        if self.auto_naming.get():
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            return f"detection_{timestamp}.jpg"

        # 处理用户自定义文件名
        custom_name = self.filename_entry.get().strip()
        # 移除已有扩展名
        if '.' in custom_name:
            custom_name = custom_name.rsplit('.', 1)[0]
        return f"{custom_name}.jpg"

    def run_detection(self):
        """修复：使用OpenCV保存结果"""
        if not hasattr(self, 'image_path'):
            messagebox.showwarning("未选择图片", "请先选择要检测的图片")
            return

        try:
            save_path = Path(self.save_dir) / self.generate_filename()

            # 执行检测并获取结果图像
            results = self.model.predict(self.image_path)

            # 使用OpenCV保存结果
            result_img = results[0].plot()  # 获取带标注的BGR格式图像
            cv2.imwrite(str(save_path), result_img)

            # 显示结果并提示
            self.show_image(str(save_path), self.result_panel)
            messagebox.showinfo("保存成功",
                                f"检测结果已保存到:\n{str(save_path)}\n\n文件大小: {save_path.stat().st_size // 1024}KB")

        except Exception as e:
            messagebox.showerror("保存失败", f"无法保存结果:\n{str(e)}")

    def open_save_dir(self, event=None):
        """打开保存目录"""
        if Path(self.save_dir).exists():
            os.startfile(self.save_dir)
        else:
            messagebox.showwarning("路径不存在", "指定的保存路径不存在，请重新设置")

    def switch_model(self):
        """切换官方/自定义模型"""
        if "官方" in self.current_model:
            self.model = YOLO(".demo-mhj/runs/detect/train22/weights/best.pt")
            self.current_model = "自定义模型 (best.pt)"
        else:
            self.model = YOLO("yolo11n.pt")
            self.current_model = "官方模型 (yolo11n.pt)"
        self.model_label.config(text=f"当前模型: {self.current_model}")

    def load_config(self):
        """加载配置文件"""
        default_dir = str(Path.home() / "YOLO_Results")
        self.config = {
            "save_dir": default_dir,
            "auto_naming": True,
            "custom_name": "detection_result"
        }

        try:
            if self.config_path.exists():
                with open(self.config_path, 'r') as f:
                    self.config.update(json.load(f))
        except Exception as e:
            messagebox.showwarning("配置加载失败", f"无法读取配置文件:\n{str(e)}")

        self.save_dir = self.config["save_dir"]
        # 确保目录存在
        Path(self.save_dir).mkdir(parents=True, exist_ok=True)

    def save_config(self):
        """保存配置到文件"""
        self.config.update({
            "save_dir": self.save_dir,
            "auto_naming": self.auto_naming.get(),
            "custom_name": self.filename_entry.get()
        })
        try:
            with open(self.config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            messagebox.showerror("配置保存失败", f"无法保存设置:\n{str(e)}")

    # 自动命名格式示例：detection_20230815_143022.jpg
    def generate_filename(self):
        if self.auto_naming.get():
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            return f"detection_{timestamp}.jpg"
        return f"{self.filename_entry.get().strip()}.jpg"

    def run_detection(self):
        """改进后的检测方法"""
        if not hasattr(self, 'image_path'):
            messagebox.showwarning("未选择图片", "请先选择要检测的图片")
            return

        try:
            # 生成保存路径
            save_path = Path(self.save_dir) / self.generate_filename()

            # 执行检测并保存
            results = self.model.predict(self.image_path)
            results[0].save(filename=str(save_path))

            # 显示保存反馈
            self.show_image(str(save_path), self.result_panel)
            messagebox.showinfo("保存成功",
                                f"检测结果已保存到:\n{str(save_path)}\n\n文件大小: {save_path.stat().st_size // 1024}KB")

        except Exception as e:
            messagebox.showerror("保存失败", f"无法保存结果:\n{str(e)}")

    def load_image(self):
        """加载图片并显示预览"""
        path = filedialog.askopenfilename(filetypes=[("图片文件", "*.jpg;*.png;*.jpeg")])
        if path:
            self.show_image(path, self.original_panel)
            self.image_path = path

    def show_image(self, path, panel):
        """在指定面板显示图片"""
        image = Image.open(path)
        w, h = image.size
        ratio = min(400/w, 400/h)
        image = image.resize((int(w*ratio), int(h*ratio)))
        photo = ImageTk.PhotoImage(image)
        panel.config(image=photo)
        panel.image = photo  # 保持引用


class YOLO_GUI(YOLO_GUI):  # 继承原有类进行修改
    def switch_model(self):
        """改进后的模型切换方法"""
        # 弹出模型选择对话框
        model_path = filedialog.askopenfilename(
            title="选择模型文件",
            filetypes=[("PyTorch 模型", "*.pt"), ("所有文件", "*.*")]
        )

        if not model_path:  # 用户取消选择
            return

        try:
            # 尝试加载模型
            new_model = YOLO(model_path)
            # 验证模型是否有效
            if not hasattr(new_model, 'predict'):
                raise ValueError("无效的 YOLO 模型")

            # 更新模型和显示信息
            self.model = new_model
            self.current_model = f"自定义模型: {model_path}"
            self.model_label.config(
                text=f"当前模型: {model_path}",
                fg="green"  # 用绿色表示加载成功
            )
            messagebox.showinfo("模型加载", "模型切换成功！")

        except Exception as e:
            # 错误处理
            self.model_label.config(
                text=f"模型加载失败: {str(e)}",
                fg="red"  # 用红色表示错误
            )
            messagebox.showerror("模型错误", f"无法加载模型:\n{str(e)}")



if __name__ == "__main__":
    root = Tk()
    app = YOLO_GUI(root)
    root.mainloop()
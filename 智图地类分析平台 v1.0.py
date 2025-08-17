import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
from PIL import Image, ImageTk
import os
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties

# 定义分类体系
CLASS_DEFINITIONS = {
    1: ("水域", "Water Areas", "#1f77b4"),
    2: ("林地", "Trees", "#2ca02c"),
    4: ("淹没植被", "Flooded Vegetation Areas", "#17becf"),
    5: ("耕地", "Crops", "#ff7f0e"),
    7: ("建筑区", "Built Areas", "#d62728"),
    8: ("裸地", "Bare Ground Areas", "#8c564b"),
    9: ("雪/冰", "Snow/Ice", "#ffffff"),
    10: ("云", "Clouds", "#e7e7e7"),
    11: ("牧场", "Rangelands Areas", "#bcbd22")
}


class LandCoverClassifier:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.image_data = None
        self.result = None
        self.fig = None
        self.load_or_train_model()

    def generate_training_data(self):
        """生成模拟训练数据"""
        np.random.seed(42)
        num_samples = 2000  # 每类样本数
        num_features = 10  # 模拟10个光谱波段

        # 为每个类别生成具有不同统计特性的数据
        distributions = {
            1: (0.1, 0.05),  # 水域 - 低反射率
            2: (0.3, 0.1),  # 林地
            4: (0.25, 0.08),  # 淹没植被
            5: (0.5, 0.15),  # 耕地
            7: (0.7, 0.2),  # 建筑区
            8: (0.9, 0.1),  # 裸地
            9: (0.95, 0.02),  # 雪/冰
            10: (0.8, 0.1),  # 云
            11: (0.4, 0.12)  # 牧场
        }

        X = []
        y = []

        for class_id, (mean, std) in distributions.items():
            class_data = np.random.normal(loc=mean, scale=std,
                                          size=(num_samples, num_features))
            X.append(class_data)
            y.extend([class_id] * num_samples)

        X = np.vstack(X)
        y = np.array(y)

        return X, y

    def train_model(self):
        """训练并保存随机森林模型"""
        X, y = self.generate_training_data()

        # 数据标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 训练模型
        model = RandomForestClassifier(n_estimators=200,
                                       max_depth=15,
                                       random_state=42,
                                       class_weight='balanced')
        model.fit(X_scaled, y)

        # 保存模型和标准化器
        joblib.dump(model, 'land_cover_model_v2.pkl')
        joblib.dump(scaler, 'land_cover_scaler_v2.pkl')

        return model, scaler

    def load_or_train_model(self):
        """加载或训练模型"""
        model_file = 'land_cover_model_v2.pkl'
        scaler_file = 'land_cover_scaler_v2.pkl'

        if os.path.exists(model_file) and os.path.exists(scaler_file):
            self.model = joblib.load(model_file)
            self.scaler = joblib.load(scaler_file)
        else:
            print('正在训练模型...这可能需要几分钟')
            self.model, self.scaler = self.train_model()

    def preprocess_image(self, image):
        """预处理上传的图像"""
        img_array = np.array(image)

        # 如果是RGB图像，扩展为多波段模拟数据
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            # 模拟10个波段（实际应用中应使用真实多光谱数据）
            bands = []
            bands.append(img_array[:, :, 0])  # 红
            bands.append(img_array[:, :, 1])  # 绿
            bands.append(img_array[:, :, 2])  # 蓝
            bands.append((bands[0] + bands[1]) / 2)  # 模拟红边
            bands.append((bands[1] + bands[2]) / 2)  # 模拟近红外
            bands.append(bands[0] * 0.7 + bands[2] * 0.3)  # 模拟短波红外1
            bands.append(bands[0] * 0.5 + bands[2] * 0.5)  # 模拟短波红外2
            bands.append(np.sqrt(bands[0] ** 2 + bands[1] ** 2))  # 模拟植被指数
            bands.append(bands[0] - bands[1])  # 模拟NDVI
            bands.append(np.mean(img_array, axis=2))  # 全色波段

            multi_band = np.dstack(bands)
            return multi_band.astype(np.float32) / 255.0

        elif len(img_array.shape) == 2:
            # 灰度图像扩展为多波段
            return np.dstack([img_array] * 10).astype(np.float32) / 255.0

        return img_array.astype(np.float32) / 255.0

    def predict_image(self):
        """预测图像分类"""
        if self.image_data is None:
            print("请先加载图像")
            return

        h, w, b = self.image_data.shape
        data_2d = self.image_data.reshape(h * w, b)

        # 标准化
        data_scaled = self.scaler.transform(data_2d)

        # 预测
        predictions = self.model.predict(data_scaled)

        # 重塑为图像形状
        self.result = predictions.reshape(h, w)
        self.visualize_results()

    def create_legend(self):
        """创建分类图例"""
        legend_elements = []
        for class_id, (cn_name, en_name, color) in CLASS_DEFINITIONS.items():
            legend_elements.append(
                Patch(facecolor=color,
                      edgecolor='black',
                      label=f"{class_id}: {cn_name} ({en_name})")
            )
        return legend_elements

    def visualize_results(self):
        """可视化分类结果"""
        if self.result is None:
            print("没有可显示的结果")
            return

        if self.fig is not None:
            plt.close(self.fig)

        # 设置matplotlib使用宋体
        plt.rcParams['font.sans-serif'] = ['SimSun']  # SimSun是宋体的英文名
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

        self.fig = Figure(figsize=(15, 10), dpi=100)

        # 显示原始图像
        ax1 = self.fig.add_subplot(2, 2, 1)
        ax1.imshow(self.image_data[:, :, :3])  # 显示前三个波段作为RGB
        ax1.set_title("原始图像", fontproperties='SimSun')
        ax1.axis('off')

        # 显示分类结果
        ax2 = self.fig.add_subplot(2, 2, 2)
        colors = [color for _, _, color in CLASS_DEFINITIONS.values()]
        cmap = ListedColormap(colors)

        im = ax2.imshow(self.result, cmap=cmap,
                        vmin=min(CLASS_DEFINITIONS.keys()),
                        vmax=max(CLASS_DEFINITIONS.keys()))
        ax2.set_title("分类结果", fontproperties='SimSun')
        ax2.axis('off')

        # 添加图例
        legend_elements = self.create_legend()
        ax2.legend(handles=legend_elements,
                   loc='center left',
                   bbox_to_anchor=(1.05, 0.5),
                   title="土地覆盖类别",
                   prop={'family': 'SimSun'})

        # 显示统计信息
        ax3 = self.fig.add_subplot(2, 2, 3)
        unique, counts = np.unique(self.result, return_counts=True)
        total_pixels = np.sum(counts)

        # 按类别ID排序
        sorted_indices = np.argsort(unique)
        unique = unique[sorted_indices]
        counts = counts[sorted_indices]

        # 获取类别名称和颜色
        class_names = [CLASS_DEFINITIONS[uid][0] for uid in unique]
        class_colors = [CLASS_DEFINITIONS[uid][2] for uid in unique]

        # 计算百分比
        percentages = (counts / total_pixels) * 100

        # 创建条形图
        bars = ax3.bar(class_names, percentages, color=class_colors)

        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax3.annotate(f'{height:.1f}%',
                         xy=(bar.get_x() + bar.get_width() / 2, height),
                         xytext=(0, 3),
                         textcoords="offset points",
                         ha='center', va='bottom')

        ax3.set_ylabel('占比 (%)', fontproperties='SimSun')
        ax3.set_title('各类土地覆盖面积占比', fontproperties='SimSun')

        # 设置刻度标签字体
        for label in ax3.get_xticklabels():
            label.set_fontproperties('SimSun')
        for label in ax3.get_yticklabels():
            label.set_fontproperties('SimSun')

        plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')

        self.fig.tight_layout()


class LandCoverApp:
    def __init__(self, root, classifier):
        self.root = root
        self.classifier = classifier
        self.image_path = None
        self.image_tk = None
        self.result_figure = None
        self.canvas = None

        # 定义字体
        self.default_font = ('宋体', 10)
        self.title_font = ('宋体', 12, 'bold')
        self.small_font = ('宋体', 9)

        self.setup_ui()

    def setup_ui(self):
        """设置用户界面"""
        self.root.title("智图地类分析平台 v1.0")
        self.root.geometry("1200x800")

        # 设置全局字体
        self.root.option_add('*Font', self.default_font)

        # 设置主题风格
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure('TFrame', background='#f0f0f0')
        self.style.configure('TButton', font=self.default_font, padding=5)
        self.style.configure('TLabel', background='#f0f0f0', font=self.default_font)
        self.style.configure('Header.TLabel', font=self.title_font)
        self.style.configure('TLabelframe.Label', font=self.title_font)
        self.style.configure('TLabelframe', font=self.default_font)

        # 主框架
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 顶部控制面板
        self.control_frame = ttk.Frame(self.main_frame)
        self.control_frame.pack(fill=tk.X, pady=(0, 10))

        # 图像加载区域
        self.image_frame = ttk.LabelFrame(self.main_frame, text="图像预览", padding=10)
        self.image_frame.pack(fill=tk.BOTH, expand=True, side=tk.LEFT)

        # 结果展示区域
        self.result_frame = ttk.LabelFrame(self.main_frame, text="分类结果", padding=10)
        self.result_frame.pack(fill=tk.BOTH, expand=True, side=tk.RIGHT)

        # 控制按钮
        self.btn_load = ttk.Button(self.control_frame, text="加载图像", command=self.load_image)
        self.btn_load.pack(side=tk.LEFT, padx=5)

        self.btn_classify = ttk.Button(self.control_frame, text="开始分类", command=self.classify_image)
        self.btn_classify.pack(side=tk.LEFT, padx=5)
        self.btn_classify.state(['disabled'])

        self.btn_clear = ttk.Button(self.control_frame, text="清除结果", command=self.clear_results)
        self.btn_clear.pack(side=tk.LEFT, padx=5)

        self.btn_export = ttk.Button(self.control_frame, text="导出结果", command=self.export_results)
        self.btn_export.pack(side=tk.LEFT, padx=5)
        self.btn_export.state(['disabled'])

        # 图像显示区域
        self.image_label = ttk.Label(self.image_frame, text="请加载图像文件", anchor='center')
        self.image_label.pack(fill=tk.BOTH, expand=True)

        # 结果显示区域
        self.result_label = ttk.Label(self.result_frame, text="分类结果将显示在这里", anchor='center')
        self.result_label.pack(fill=tk.BOTH, expand=True)

        # 状态栏
        self.status_var = tk.StringVar()
        self.status_var.set("就绪")
        self.status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN)
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)

        # 分类图例
        self.legend_frame = ttk.LabelFrame(self.root, text="分类图例", padding=10)
        self.legend_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.create_legend()

    def create_legend(self):
        """创建分类图例"""
        for widget in self.legend_frame.winfo_children():
            widget.destroy()

        row, col = 0, 0
        for class_id, (cn_name, en_name, color) in CLASS_DEFINITIONS.items():
            frame = ttk.Frame(self.legend_frame)
            frame.grid(row=row, column=col, padx=5, pady=2, sticky='w')

            # 颜色方块
            color_canvas = tk.Canvas(frame, width=20, height=20, bg=color, bd=1, relief='solid')
            color_canvas.pack(side=tk.LEFT, padx=(0, 5))

            # 类别标签 - 使用宋体
            label = ttk.Label(frame, text=f"{class_id}: {cn_name}", font=self.small_font)
            label.pack(side=tk.LEFT)

            col += 1
            if col > 3:  # 每行显示4个图例
                col = 0
                row += 1

    def load_image(self):
        """加载图像文件"""
        filetypes = [
            ("图像文件", "*.png;*.jpg;*.jpeg;*.tif;*.tiff"),
            ("所有文件", "*.*")
        ]

        file_path = filedialog.askopenfilename(
            title="选择图像文件",
            filetypes=filetypes
        )

        if file_path:
            try:
                self.status_var.set("正在加载图像...")
                self.root.update()

                self.image_path = file_path
                image = Image.open(file_path)

                # 确保图像是RGB模式
                if image.mode != 'RGB':
                    image = image.convert('RGB')

                # 调整图像大小以适应预览
                max_size = (600, 400)
                image.thumbnail(max_size, Image.Resampling.LANCZOS)

                # 转换为Tkinter可显示的格式
                self.image_tk = ImageTk.PhotoImage(image)

                # 显示图像
                self.image_label.config(image=self.image_tk)
                self.image_label.image = self.image_tk  # 保持引用避免被垃圾回收

                # 预处理图像数据
                self.classifier.image_data = self.classifier.preprocess_image(image)

                # 启用分类按钮
                self.btn_classify.state(['!disabled'])
                self.btn_export.state(['disabled'])

                self.status_var.set(f"已加载图像: {os.path.basename(file_path)}")

            except Exception as e:
                messagebox.showerror("错误", f"加载图像时出错: {str(e)}")
                self.status_var.set("图像加载失败")

    def classify_image(self):
        """执行图像分类"""
        try:
            self.status_var.set("正在分类...")
            self.root.update()

            # 执行分类
            self.classifier.predict_image()

            # 在GUI中显示结果
            self.display_results()

            # 启用导出按钮
            self.btn_export.state(['!disabled'])

            self.status_var.set("分类完成")

        except Exception as e:
            messagebox.showerror("错误", f"分类过程中出错: {e}")
            self.status_var.set("分类失败")

    def display_results(self):
        """在GUI中显示分类结果"""
        if self.classifier.fig is None:
            return

        # 清除之前的结果
        if self.canvas:
            self.canvas.get_tk_widget().destroy()

        # 创建新的画布
        self.canvas = FigureCanvasTkAgg(self.classifier.fig, master=self.result_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 更新图例
        self.create_legend()

    def clear_results(self):
        """清除结果"""
        if self.canvas:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None

        self.result_label.config(image='', text="分类结果将显示在这里")
        self.btn_export.state(['disabled'])

        if self.image_path:
            self.status_var.set(f"已加载图像: {os.path.basename(self.image_path)}")
        else:
            self.status_var.set("就绪")

    def export_results(self):
        """导出分类结果"""
        if self.classifier.result is None:
            messagebox.showwarning("警告", "没有可导出的结果")
            return

        file_path = filedialog.asksaveasfilename(
            title="保存分类结果",
            defaultextension=".png",
            filetypes=[("PNG图像", "*.png"), ("所有文件", "*.*")]
        )

        if file_path:
            try:
                self.status_var.set("正在导出结果...")
                self.root.update()

                # 保存分类结果图像
                fig = self.classifier.fig
                fig.savefig(file_path, dpi=300, bbox_inches='tight')

                self.status_var.set(f"结果已保存到: {file_path}")
                messagebox.showinfo("成功", "分类结果已成功导出")

            except Exception as e:
                messagebox.showerror("错误", f"导出结果时出错: {e}")
                self.status_var.set("导出失败")


def main():
    root = tk.Tk()
    classifier = LandCoverClassifier()
    app = LandCoverApp(root, classifier)
    root.mainloop()


if __name__ == "__main__":
    main()
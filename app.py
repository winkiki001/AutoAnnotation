# 导入系统模块，用于退出应用程序等
import sys
# 导入json模块，用于读写配置文件
import json
# 导入os模块，用于文件路径操作
import os
# 导入shutil模块，用于文件复制等操作
import shutil
# 导入yaml模块，用于处理YOLOv8的data.yaml文件
import yaml
# 导入traceback模块，用于打印异常信息
import traceback
import base64
# 导入random模块，用于图片随机分配到训练/验证集
import random
# 导入zipfile模块，用于项目打包
import zipfile
# 尝试导入OpenCV库，用于图像和视频处理
try:
    import cv2
except ImportError:
    print("错误: 缺少 OpenCV 库。请使用 'pip install opencv-python' 安装它。")
    sys.exit(1)

# 从PyQt5.QtWidgets导入GUI组件
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QMenuBar, QMenu, QAction, QFileDialog, 
    QGraphicsView, QGraphicsScene, QGraphicsRectItem, QInputDialog, 
    QGraphicsSimpleTextItem, QDockWidget, QListWidget, QListWidgetItem, 
    QPushButton, QVBoxLayout, QWidget, QMessageBox, QDialog, QFormLayout,
    QLineEdit, QDialogButtonBox, QLabel, QProgressDialog, QTextEdit, QTabWidget,
    QHBoxLayout, QScrollArea, QCheckBox, QSpinBox, QTableWidget, QTableWidgetItem, QHeaderView, QStyle
)
# 从PyQt5.QtGui导入图形相关组件
from PyQt5.QtGui import QPixmap, QPen, QColor, QBrush, QPainterPath
# 从PyQt5.QtCore导入核心功能组件
from PyQt5.QtCore import Qt, QPointF, QRectF, QThread, pyqtSignal, QBuffer, QIODevice, QUrl, QSizeF
# 导入ultralytics库，用于YOLO模型推理
from ultralytics import YOLO
# 从PyQt5.QtMultimedia导入多媒体相关组件（虽然视频播放功能已移除，但部分导入可能仍存在）
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
# 从PyQt5.QtMultimediaWidgets导入多媒体UI组件（同上）
from PyQt5.QtMultimediaWidgets import QVideoWidget

# 全局配置文件名
CONFIG_FILE = "config.json"
# 项目配置文件名
PROJECT_CONFIG_FILE = "project_config.json"
# 颜色调色板，用于不同标签的显示颜色
COLOR_PALETTE = [QColor(255, 82, 82), QColor(129, 236, 236), QColor(130, 255, 77), QColor(255, 165, 0), QColor(0, 117, 220), QColor(255, 0, 255), QColor(0, 255, 0), QColor(255, 255, 0), QColor(0, 0, 255), QColor(128, 0, 128), QColor(0, 128, 128), QColor(128, 128, 0)]

# --- 对话框类定义 ---
# AI配置对话框类
class AiConfigDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("配置AI模型") # 设置窗口标题
        self.layout = QFormLayout(self) # 使用表单布局
        self.api_url_input = QLineEdit(self) # API URL输入框
        self.model_name_input = QLineEdit(self) # 模型名称输入框
        self.layout.addRow(QLabel("API URL (e.g., http://localhost:11434/api/generate):"), self.api_url_input) # 添加API URL行
        self.layout.addRow(QLabel("Model Name (e.g., minicpm-v-2_6):"), self.model_name_input) # 添加模型名称行
        # 添加确定和取消按钮
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.buttons.accepted.connect(self.accept) # 连接确定按钮的信号到accept槽
        self.buttons.rejected.connect(self.reject) # 连接取消按钮的信号到reject槽
        self.layout.addWidget(self.buttons) # 将按钮添加到布局中

    # 获取输入框的值
    def get_values(self):
        return self.api_url_input.text(), self.model_name_input.text()

    # 设置输入框的值
    def set_values(self, api_url, model_name):
        self.api_url_input.setText(api_url)
        self.model_name_input.setText(model_name)

# 标注修改对话框类
class AnnotationDialog(QDialog):
    def __init__(self, parent, current_label, current_confidence, all_labels):
        super().__init__(parent)
        self.setWindowTitle("修改标注") # 设置窗口标题
        layout = QFormLayout(self) # 使用表单布局
        self.label_input = QLineEdit(current_label, self) # 标签输入框，显示当前标签
        self.confidence_input = QLineEdit(f"{current_confidence:.2f}", self) # 置信度输入框，显示当前置信度
        layout.addRow("标签:", self.label_input) # 添加标签行
        layout.addRow("置信度 (0.0-1.0):", self.confidence_input) # 添加置信度行
        # 添加确定和取消按钮
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        button_box.accepted.connect(self.accept) # 连接确定按钮的信号到accept槽
        button_box.rejected.connect(self.reject) # 连接取消按钮的信号到reject槽
        layout.addWidget(button_box) # 将按钮添加到布局中

    # 获取输入框的值
    def get_values(self):
        new_label = self.label_input.text().strip().lower() # 获取新标签并转换为小写
        try:
            new_confidence = float(self.confidence_input.text()) # 获取新置信度并转换为浮点数
            new_confidence = max(0.0, min(1.0, new_confidence)) # 限制置信度在0.0到1.0之间
        except ValueError:
            new_confidence = 1.0 # 如果输入无效，默认置信度为1.0
        return new_label, new_confidence

# 视频处理设置对话框类
class VideoProcessingDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("视频处理设置") # 设置窗口标题
        self.layout = QFormLayout(self) # 使用表单布局
        self.frame_skip_input = QSpinBox(self) # 帧跳过间隔输入框
        self.frame_skip_input.setRange(1, 1000); self.frame_skip_input.setValue(30) # 设置范围和默认值
        self.layout.addRow("每隔 N 帧处理一帧:", self.frame_skip_input) # 添加帧跳过间隔行
        # 添加确定和取消按钮
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.buttons.accepted.connect(self.accept); # 连接确定按钮的信号到accept槽
        self.buttons.rejected.connect(self.reject) # 连接取消按钮的信号到reject槽
        self.layout.addWidget(self.buttons) # 将按钮添加到布局中

    # 获取帧跳过间隔的值
    def get_frame_skip(self):
        return self.frame_skip_input.value()

# --- 可编辑的边界框项 ---
# --- 可编辑的边界框项 ---
# 可编辑的矩形框类，继承自QGraphicsRectItem
class EditableRectItem(QGraphicsRectItem):
    handle_size = 10.0; handle_space = -5.0 # 句柄大小和间距
    def __init__(self, rect, annotation_ref):
        super().__init__(rect)
        self.annotation_ref = annotation_ref; self.handles = {}; self.handle_selected = None # 标注引用，句柄字典，当前选中的句柄
        self.mouse_press_pos = None; self.mouse_press_rect = None # 鼠标按下位置和矩形框状态
        self.setAcceptHoverEvents(True); self.setFlag(QGraphicsRectItem.ItemIsSelectable, True) # 接受悬停事件，可选中
        self.setFlag(QGraphicsRectItem.ItemIsMovable, True); self.setFlag(QGraphicsRectItem.ItemSendsGeometryChanges, True) # 可移动，发送几何变化信号
        self.update_handles_pos() # 更新句柄位置

    # 计算句柄位置
    def handle_positions(self):
        size = self.handle_size; space = self.handle_space; r = self.rect() # 获取矩形框和句柄参数
        return {1: QPointF(r.left() - space, r.top() - space), 2: QPointF(r.center().x(), r.top() - space), 3: QPointF(r.right() + space, r.top() - space), 4: QPointF(r.left() - space, r.center().y()), 5: QPointF(r.right() + space, r.center().y()), 6: QPointF(r.left() - space, r.bottom() + space), 7: QPointF(r.center().x(), r.bottom() + space), 8: QPointF(r.right() + space, r.bottom() + space)} # 返回8个句柄的位置

    # 更新句柄在场景中的位置
    def update_handles_pos(self):
        for i, pos in self.handle_positions().items(): # 遍历所有句柄位置
            if i in self.handles: self.handles[i].setPos(pos) # 如果句柄已存在，更新其位置
            else:
                # 否则创建新的句柄矩形项
                handle = QGraphicsRectItem(QRectF(-self.handle_size/2, -self.handle_size/2, self.handle_size, self.handle_size), self)
                handle.setBrush(QColor("white")); handle.setPen(QPen(QColor("black"), 1.0)); self.handles[i] = handle # 设置句柄颜色和边框
        self.show_handles(self.isSelected()) # 根据选中状态显示/隐藏句柄

    # 显示或隐藏句柄
    def show_handles(self, show): [h.setVisible(show) for h in self.handles.values()] # 遍历所有句柄并设置可见性

    # 鼠标悬停移动事件
    def hoverMoveEvent(self, event):
        if self.isSelected(): # 如果当前矩形框被选中
            for i, pos in self.handle_positions().items(): # 遍历所有句柄位置
                # 如果鼠标在某个句柄上，改变鼠标光标形状
                if QRectF(pos - QPointF(self.handle_size/2, self.handle_size/2), QSizeF(self.handle_size, self.handle_size)).contains(event.pos()):
                    if i in [1, 8]: self.setCursor(Qt.SizeFDiagCursor) # 左上/右下对角线调整
                    elif i in [3, 6]: self.setCursor(Qt.SizeBDiagCursor) # 右上/左下对角线调整
                    elif i in [2, 7]: self.setCursor(Qt.SizeVerCursor) # 垂直调整
                    elif i in [4, 5]: self.setCursor(Qt.SizeHorCursor) # 水平调整
                    return
        self.setCursor(Qt.ArrowCursor); super().hoverMoveEvent(event) # 默认光标为箭头，并调用父类方法

    # 右键菜单事件
    def contextMenuEvent(self, event):
        menu = QMenu(); parent_window = self.scene().views()[0].parent_window # 创建菜单，获取主窗口引用
        for label_name in parent_window.labels.keys(): # 为每个标签创建菜单项
            action = QAction(label_name, menu); action.triggered.connect(lambda checked, l=label_name: self.change_label(l)); menu.addAction(action)
        menu.addSeparator(); edit_action = QAction("修改标注...", menu); edit_action.triggered.connect(self.edit_annotation_dialog); menu.addAction(edit_action) # 添加修改标注菜单项
        menu.addSeparator(); delete_action = QAction("删除此框", menu); delete_action.triggered.connect(self.delete_item); menu.addAction(delete_action) # 添加删除菜单项
        menu.exec_(event.screenPos()) # 显示菜单

    # 删除当前矩形框
    def delete_item(self):
        parent_window = self.scene().views()[0].parent_window # 获取主窗口引用
        parent_window.delete_annotations([self.annotation_ref]) # 调用主窗口方法删除标注

    # 弹出修改标注对话框
    def edit_annotation_dialog(self):
        parent_window = self.scene().views()[0].parent_window # 获取主窗口引用
        current_label = self.annotation_ref['label']; current_confidence = self.annotation_ref.get('confidence', 1.0) # 获取当前标签和置信度
        dialog = AnnotationDialog(parent_window, current_label, current_confidence, list(parent_window.labels.keys())) # 创建标注对话框
        if dialog.exec_() == QDialog.Accepted: # 如果对话框接受
            new_label, new_confidence = dialog.get_values() # 获取新标签和置信度
            if not new_label: QMessageBox.warning(parent_window, "输入无效", "标签不能为空。"); return # 标签不能为空检查
            if new_label not in parent_window.labels: parent_window.add_label(new_label, select_after_add=False) # 如果是新标签，添加到标签列表
            self.annotation_ref['label'] = new_label; self.annotation_ref['confidence'] = new_confidence # 更新标注引用
            parent_window.update_label_for_rect(self); parent_window.save_annotations_for_current_image() # 更新矩形框显示和保存标注

    # 改变标签
    def change_label(self, new_label):
        self.annotation_ref['label'] = new_label; parent_window = self.scene().views()[0].parent_window # 更新标注引用，获取主窗口引用
        parent_window.update_label_for_rect(self); parent_window.save_annotations_for_current_image() # 更新矩形框显示和保存标注

    # 鼠标按下事件
    def mousePressEvent(self, event):
        self.handle_selected = None # 重置选中的句柄
        for i, pos in self.handle_positions().items(): # 遍历所有句柄位置
            # 如果鼠标在某个句柄上，选中该句柄并记录鼠标位置和矩形框状态
            if QRectF(pos - QPointF(self.handle_size/2, self.handle_size/2), QSizeF(self.handle_size, self.handle_size)).contains(event.pos()):
                self.handle_selected = i; self.mouse_press_pos = event.pos(); self.mouse_press_rect = self.rect(); return
        super().mousePressEvent(event) # 调用父类方法

    # 鼠标移动事件
    def mouseMoveEvent(self, event):
        if self.handle_selected is not None: # 如果有句柄被选中
            delta = event.pos() - self.mouse_press_pos; rect = self.mouse_press_rect # 计算鼠标移动的增量和原始矩形框
            # 根据选中的句柄调整矩形框的大小和位置
            if self.handle_selected == 1: rect.setTopLeft(rect.topLeft() + delta)
            elif self.handle_selected == 2: rect.setTop(rect.top() + delta.y())
            elif self.handle_selected == 3: rect.setTopRight(rect.topRight() + delta)
            elif self.handle_selected == 4: rect.setLeft(rect.left() + delta.x())
            elif self.handle_selected == 5: rect.setRight(rect.right() + delta.x())
            elif self.handle_selected == 6: rect.setBottomLeft(rect.bottomLeft() + delta)
            elif self.handle_selected == 7: rect.setBottom(rect.bottom() + delta.y())
            elif self.handle_selected == 8: rect.setBottomRight(rect.bottomRight() + delta)
            self.setRect(rect); self.update_handles_pos() # 更新矩形框和句柄位置
        else: super().mouseMoveEvent(event) # 调用父类方法

    # 鼠标释放事件
    def mouseReleaseEvent(self, event): self.handle_selected = None; super().mouseReleaseEvent(event) # 重置选中的句柄，调用父类方法

    # 项变化事件
    def itemChange(self, change, value):
        if change == QGraphicsRectItem.ItemPositionHasChanged or change == QGraphicsRectItem.ItemTransformHasChanged: # 如果位置或变换发生变化
            new_rect = self.rect() # 获取新的矩形框
            # 更新标注引用中的坐标
            self.annotation_ref['x_min'] = new_rect.x(); self.annotation_ref['y_min'] = new_rect.y()
            self.annotation_ref['x_max'] = new_rect.x() + new_rect.width(); self.annotation_ref['y_max'] = new_rect.y() + new_rect.height()
            parent_window = self.scene().views()[0].parent_window # 获取主窗口引用
            parent_window.save_annotations_for_current_image(); parent_window.update_label_for_rect(self) # 保存标注并更新矩形框显示
        if change == QGraphicsRectItem.ItemSelectedHasChanged: self.update_handles_pos() # 如果选中状态改变，更新句柄位置
        return super().itemChange(change, value) # 调用父类方法

# --- AI工作线程 ---
# --- AI工作线程 ---
# YOLO检测工作线程类
class YoloDetectWorker(QThread):
    finished = pyqtSignal(list); error = pyqtSignal(str) # 定义完成和错误信号
    def __init__(self, image_path, custom_labels=None, thresholds=None):
        super().__init__()
        self.image_path = image_path; self.custom_labels = custom_labels # 图片路径和自定义标签
        self.thresholds = thresholds if thresholds else {"__default__": 0.1} # 置信度阈值

    def run(self):
        try:
            model = YOLO('yolov8x-worldv2.pt') # 加载YOLO模型
            if self.custom_labels: model.set_classes(self.custom_labels) # 如果有自定义标签，设置模型类别
            default_conf = self.thresholds.get("__default__", 0.1) # 获取默认置信度
            # 进行预测，conf为置信度阈值，iou为IoU阈值，verbose=False不打印详细信息
            results = model.predict(self.image_path, conf=default_conf, iou=0.5, verbose=False)
            detections = [] # 初始化检测结果列表
            if results and results[0]: # 如果有检测结果
                for box in results[0].boxes: # 遍历每个边界框
                    try:
                        label = results[0].names[int(box.cls[0])]; confidence = float(box.conf[0]) # 获取标签和置信度
                        if confidence < self.thresholds.get(label, default_conf): continue # 如果置信度低于阈值，跳过
                        xyxy = box.xyxy[0].cpu().numpy(); x_min, y_min, x_max, y_max = xyxy # 获取边界框坐标
                        rect = QRectF(x_min, y_min, x_max - x_min, y_max - y_min) # 创建QRectF对象
                        if rect.width() > 0 and rect.height() > 0: detections.append({'label': label, 'rect': rect, 'confidence': confidence}) # 添加有效检测结果
                    except Exception as e: print(f"[YOLO Worker] Error processing box: {e}") # 打印处理边界框时的错误
            if detections: self.finished.emit(detections) # 如果有检测结果，发送完成信号
            else: self.error.emit("YOLO-World 未能检测到任何物体。") # 否则发送错误信号
        except Exception as e: self.error.emit(f"YOLO-World 预测失败: {e}\n{traceback.format_exc()}") # 打印预测失败的错误信息

class LLMDetectWorker(QThread):
    finished = pyqtSignal(list); error = pyqtSignal(str)
    def __init__(self, image_path, llm_caller, prompt):
        super().__init__()
        self.image_path = image_path; self.llm_caller = llm_caller; self.prompt = prompt

    def run(self):
        try:
            response = self.llm_caller(self.image_path, self.prompt)
            content = response.get("response", "")
            print("--- LLM API Response ---")
            print(content)
            print("------------------------")
            detections = []
            # Example expected format: [box: (x1, y1, x2, y2), label: 'cat']
            import re
            matches = re.findall(r"[box: \((.*?)\), label: '(.*?)'", content)
            for match in matches:
                try:
                    coords_str, label_str = match
                    coords = [float(c.strip()) for c in coords_str.split(",")]
                    rect = QRectF(coords[0], coords[1], coords[2] - coords[0], coords[3] - coords[1])
                    if rect.width() > 0 and rect.height() > 0:
                        detections.append({'label': label_str, 'rect': rect, 'confidence': 0.99})
                except Exception as e:
                    print(f"[LLM Worker] Could not parse match: {match}. Error: {e}")

            if detections:
                self.finished.emit(detections)
            else:
                error_msg = "大模型未能检测到任何物体或返回格式不正确。\n\n收到的内容见终端输出。"
                self.error.emit(error_msg)
        except Exception as e:
            self.error.emit(f"大模型标注失败: {e}")

# 视频处理工作线程类
class VideoProcessWorker(QThread):
    progress = pyqtSignal(int, int, str); finished = pyqtSignal(str); error = pyqtSignal(str) # 定义进度、完成和错误信号
    def __init__(self, video_path, project_path, labels, thresholds, frame_skip, resume_frame=0, resume_saved_count=0):
        super().__init__()
        self.video_path = video_path; self.project_path = project_path; self.labels = labels # 视频路径，项目路径，标签
        self.thresholds = thresholds; self.frame_skip = frame_skip; self.model = None # 置信度阈值，帧跳过间隔，模型
        self.resume_frame = resume_frame; self.resume_saved_count = resume_saved_count # 恢复帧和已保存帧数
        self.is_interruption_requested = False # 中断请求标志

    # 请求中断处理
    def requestInterruption(self):
        self.is_interruption_requested = True

    def run(self):
        try:
            self.model = YOLO('yolov8x-worldv2.pt') # 加载YOLO模型
            if self.labels: self.model.set_classes(list(self.labels.keys())) # 如果有标签，设置模型类别
            cap = cv2.VideoCapture(self.video_path) # 打开视频文件
            if not cap.isOpened(): self.error.emit("无法打开视频文件。"); return # 检查视频是否打开成功
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); frame_count = 0; saved_count = 0 # 获取总帧数，初始化帧计数和保存计数
            # 设置图片和标签的保存目录（train子目录）
            images_dir = os.path.join(self.project_path, "images", "train"); labels_dir = os.path.join(self.project_path, "labels", "train")
            video_basename = os.path.splitext(os.path.basename(self.video_path))[0] # 获取视频文件名（不含扩展名）

            # 如果需要从中断处恢复，设置视频帧位置
            if self.resume_frame > 0: cap.set(cv2.CAP_PROP_POS_FRAMES, self.resume_frame); frame_count = self.resume_frame; saved_count = self.resume_saved_count

            while cap.isOpened(): # 循环读取视频帧
                if self.is_interruption_requested: cap.release(); self.error.emit("处理被用户取消。"); return # 检查是否请求中断
                ret, frame = cap.read() # 读取一帧
                if not ret: break # 如果读取失败，退出循环
                frame_count += 1 # 帧计数加1
                if frame_count % self.frame_skip != 0: continue # 如果不是跳过帧的倍数，跳过当前帧
                self.progress.emit(frame_count, total_frames, f"正在处理第 {frame_count}/{total_frames} 帧...") # 发送进度信号
                default_conf = self.thresholds.get("__default__", 0.1) # 获取默认置信度
                # 对当前帧进行预测
                results = self.model.predict(frame, conf=default_conf, iou=0.5, verbose=False)
                detections = [] # 初始化检测结果列表
                if results and results[0]: # 如果有检测结果
                    for box in results[0].boxes: # 遍历每个边界框
                        label = results[0].names[int(box.cls[0])]; confidence = float(box.conf[0]) # 获取标签和置信度
                        if confidence >= self.thresholds.get(label, default_conf): detections.append(box) # 如果置信度高于阈值，添加到检测结果
                if detections: # 如果有检测到对象
                    saved_count += 1 # 保存计数加1
                    frame_filename = f"{video_basename}_frame_{frame_count}.jpg" # 生成图片文件名
                    cv2.imwrite(os.path.join(images_dir, frame_filename), frame) # 保存图片
                    label_filename = f"{video_basename}_frame_{frame_count}.txt" # 生成标签文件名
                    with open(os.path.join(labels_dir, label_filename), 'w', encoding='utf-8') as f: # 写入标签文件
                        img_h, img_w = frame.shape[:2] # 获取图片宽高
                        for box in detections:
                            label_name = results[0].names[int(box.cls[0])] # 获取标签名称
                            if label_name in self.labels: # 如果标签在项目标签列表中
                                x_center, y_center, width, height = box.xywhn[0].cpu().numpy() # 获取归一化中心坐标和宽高
                                label_index_in_list = list(self.labels.keys()).index(label_name) # 获取标签索引
                                f.write(f"{label_index_in_list} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n") # 写入YOLO格式标签
                # 定期保存处理进度
                if frame_count % 100 == 0: self.save_video_processing_state(video_basename, frame_count, saved_count)
            cap.release() # 释放视频对象
            self.save_video_processing_state(video_basename, 0, 0) # 处理完成，清除状态
            self.finished.emit(f"视频处理完成。共扫描 {frame_count} 帧，成功保存 {saved_count} 帧及其标注。") # 发送完成信号
        except Exception as e: self.error.emit(f"视频处理失败: {e}\n{traceback.format_exc()}") # 打印视频处理失败的错误信息

# 图片导入工作线程类
class ImportImageWorker(QThread):
    progress = pyqtSignal(int, int, str); finished = pyqtSignal(str); error = pyqtSignal(str)
    def __init__(self, source_paths, project_path):
        super().__init__()
        self.source_paths = source_paths; self.project_path = project_path
        self.is_interruption_requested = False

    def requestInterruption(self):
        self.is_interruption_requested = True

    def run(self):
        try:
            imported_count = 0; total_files = len(self.source_paths)
            for i, src_path in enumerate(self.source_paths):
                if self.is_interruption_requested: self.error.emit("导入被用户取消。"); return
                self.progress.emit(i, total_files, f"正在导入: {os.path.basename(src_path)}")
                try:
                    target_subdir = "train" if random.random() < 0.8 else "val"
                    images_subdir = os.path.join(self.project_path, "images", target_subdir)
                    os.makedirs(images_subdir, exist_ok=True)
                    dest_path = os.path.join(images_subdir, os.path.basename(src_path))
                    if not os.path.exists(dest_path): shutil.copy(src_path, dest_path); imported_count += 1
                except Exception as e: print(f"无法导入文件 {os.path.basename(src_path)}: {e}")
            self.finished.emit(f"成功导入 {imported_count} 张图片。")
        except Exception as e: self.error.emit(f"导入图片时出错: {e}\n{traceback.format_exc()}")

    # 保存视频处理状态
    def save_video_processing_state(self, video_basename, current_frame, saved_count):
        state_file = os.path.join(self.project_path, ".video_processing_state", f"{video_basename}.json") # 状态文件路径
        os.makedirs(os.path.dirname(state_file), exist_ok=True) # 创建目录
        with open(state_file, 'w') as f: # 写入状态文件
            json.dump({"current_frame": current_frame, "saved_count": saved_count}, f)

# --- 图片视图和主应用程序 ---
# 图片视图类，继承自QGraphicsView

# --- 图片视图和主应用程序 ---
# 图片视图类，继承自QGraphicsView
class PhotoView(QGraphicsView):
    def __init__(self, scene, parent=None):
        super(PhotoView, self).__init__(scene, parent)
        self.parent_window = parent; self.drawing = False # 父窗口引用，是否正在绘制
        self.start_point = QPointF(); self.current_rect_item = None # 绘制起始点，当前绘制的矩形项

    # 键盘按下事件
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Delete: # 如果按下Delete键
            self.parent_window.delete_selected_annotations() # 删除选中的标注
        else:
            super().keyPressEvent(event) # 调用父类方法

    # 鼠标按下事件
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.parent_window.pixmap: # 如果是左键按下且有图片加载
            self.drawing = True; self.start_point = self.mapToScene(event.pos()) # 设置绘制状态，记录起始点
            self.current_rect_item = QGraphicsRectItem(QRectF(self.start_point, self.start_point)) # 创建当前绘制的矩形项
            current_color = self.parent_window.labels.get(self.parent_window.current_label, QColor(255, 0, 0, 150)) # 获取当前标签颜色
            self.current_rect_item.setPen(QPen(current_color, 2, Qt.DashLine)); self.scene().addItem(self.current_rect_item) # 设置矩形框样式并添加到场景
        super().mousePressEvent(event) # 调用父类方法

    # 鼠标移动事件
    def mouseMoveEvent(self, event):
        if self.drawing and self.current_rect_item: self.current_rect_item.setRect(QRectF(self.start_point, self.mapToScene(event.pos())).normalized()) # 如果正在绘制，更新矩形框大小
        super().mouseMoveEvent(event) # 调用父类方法

    # 鼠标释放事件
    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.drawing and self.current_rect_item: # 如果是左键释放且正在绘制
            self.drawing = False; rect = QRectF(self.start_point, self.mapToScene(event.pos())).normalized() # 结束绘制，获取最终矩形框
            self.scene().removeItem(self.current_rect_item); self.current_rect_item = None # 从场景中移除临时矩形框
            if rect.width() > 3 and rect.height() > 3: self.parent_window.add_annotation(rect) # 如果矩形框有效，添加标注
        super().mouseReleaseEvent(event) # 调用父类方法

# 主应用程序类

class AnnotationApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智能标注"); self.setGeometry(100, 100, 1300, 850)
        self.image_path, self.pixmap = None, None; self.annotations, self.labels = [], {}
        self.current_label, self.last_added_annotation = None, None; self.color_index_counter = 0
        self.label_confidence_thresholds = {}
        self.current_project_path = None; self.current_project_name = None
        self.project_image_files = []; self.last_opened_project_image = None; self.recent_projects = []
        print("Initializing AnnotationApp - Version 1.0.0") # Added version info
        self.load_config(); self.initUI(); self.apply_stylesheet(); self.statusBar(); self.open_last_project_on_startup()

    def apply_stylesheet(self):
        self.setStyleSheet("""
            QMainWindow, QDialog { background-color: #FFFFFF; color: #333333; }
            QMenuBar { background-color: #FFFFFF; color: #333333; }
            QMenuBar::item:selected { background-color: #E0E0E0; color: #333333; }
            QMenu { background-color: #FFFFFF; color: #333333; border: 1px solid #DDDDDD; }
            QMenu::item:selected { background-color: #E0E0E0; color: #333333; }
            QDockWidget { color: #333333; font-weight: bold; }
            QDockWidget::title { background-color: #F5F5F5; text-align: center; padding: 5px; color: #333333; }
            QLabel, QCheckBox { color: #333333; }
            QListWidget { background-color: #FFFFFF; color: #333333; border: 1px solid #DDDDDD; }
            QListWidget::item:selected { background-color: #E0E0E0; color: #333333; }
            QTableWidget { background-color: #FFFFFF; color: #333333; border: 1px solid #DDDDDD; gridline-color: #EEEEEE; }
            QHeaderView::section { background-color: #F5F5F5; color: #333333; padding: 4px; border: 1px solid #DDDDDD; }
            QPushButton { background-color: #2196F3; color: white; border: none; padding: 8px 12px; border-radius: 4px; }
            QPushButton:hover { background-color: #1E88E5; }
            QPushButton:pressed { background-color: #1976D2; }
            QLineEdit, QSpinBox { background-color: #FFFFFF; color: #333333; border: 1px solid #DDDDDD; border-radius: 4px; padding: 5px; }
            QGraphicsView { border: none; background-color: #F0F0F0; } /* Light gray for the canvas background */
            QStatusBar { color: #333333; background-color: #F5F5F5; }
            QTabWidget::pane { border-top: 2px solid #DDDDDD; }
            QTabBar::tab { background: #F5F5F5; color: #333333; padding: 8px; border-top-left-radius: 4px; border-top-right-radius: 4px; }
            QTabBar::tab:selected, QTabBar::tab:hover { background: #E0E0E0; }
            QProgressDialog { background-color: #FFFFFF; color: #333333; }
            QScrollArea { border: none; background-color: #FFFFFF; }
            
            /* Toolbar and ToolButton Styling */
            QToolBar { 
                background-color: #F5F5F5; 
                border: 1px solid #DDDDDD; 
                spacing: 5px; /* Space between buttons */
                padding: 5px;
            }
            QToolButton { 
                background-color: transparent;
                border: none;
                padding: 5px; /* Padding around icon and text */
                margin: 2px; /* Margin between buttons */
                color: #333333;
                font-size: 9pt; /* Adjust font size for better fit */
                qproperty-iconSize: 24px 24px; /* Explicitly set icon size */
            }
            QToolButton:hover {
                background-color: #E0E0E0;
                border-radius: 4px;
            }
            QToolButton:pressed {
                background-color: #D0D0D0;
            }
            QToolButton:checked { /* For toggle buttons */
                background-color: #D0D0D0;
            }
            QToolButton:disabled {
                color: #AAAAAA;
            }
            QToolButton[popupMode="1"] { /* only for MenuButtonPopup */
                padding-right: 20px; /* make space for the arrow */
            }
            QToolButton::menu-button { /* the arrow part of the button */
                border: 1px solid transparent;
                border-top-right-radius: 3px;
                border-bottom-right-radius: 3px;
                width: 16px; /* 16px width to make space for the arrow */
            }
            QToolButton::menu-button:hover {
                background-color: #E0E0E0;
            }
            QToolButton::menu-arrow {
                image: url(arrow_down.png); /* You might need to provide a custom arrow image */
            }
            QToolButton::menu-arrow:open {
                image: url(arrow_up.png);
            }
            QToolButton { /* Style for buttons with text under icon */
                text-align: center; /* Center text */
                padding-top: 5px; /* Space between icon and text */
                padding-bottom: 5px;
                min-width: 60px; /* Minimum width for buttons to ensure text fits */
                max-width: 80px; /* Maximum width to prevent overly wide buttons */
            }
            QToolButton::hover {
                background-color: #E0E0E0;
            }
            QToolButton::pressed {
                background-color: #D0D0D0;
            }
            QToolButton:checked {
                background-color: #D0D0D0;
            }
            QToolButton:!hover { /* Reset background for non-hovered state */
                background-color: transparent;
            }
            QToolButton:!pressed { /* Reset background for non-pressed state */
                background-color: transparent;
            }
            QToolButton:!checked { /* Reset background for non-checked state */
                background-color: transparent;
            }
            QToolButton {
                border-radius: 5px; /* Slightly rounded corners for buttons */
            }
            QToolButton:hover {
                border-radius: 5px;
            }
            QToolButton:pressed {
                border-radius: 5px;
            }
            QToolButton:checked {
                border-radius: 5px;
            }
            QToolBar { background-color: #F5F5F5; border: 1px solid #DDDDDD; spacing: 5px; }
            QToolButton { /* General style for all tool buttons */
                background-color: transparent;
                border: none;
                padding: 5px;
                margin: 2px;
                color: #333333;
            }
            QToolButton:hover {
                background-color: #E0E0E0;
                border-radius: 3px;
            }
            QToolButton:pressed {
                background-color: #D0D0D0;
            }
            QToolButton[popupMode="1"] { /* only for MenuButtonPopup */
                padding-right: 20px; /* make space for the arrow */
            }
            QToolButton::menu-button { /* the arrow part of the button */
                border: 1px solid transparent;
                border-top-right-radius: 3px;
                border-bottom-right-radius: 3px;
                width: 16px; /* 16px width to make space for the arrow */
            }
            QToolButton::menu-button:hover {
                background-color: #E0E0E0;
            }
            QToolButton::menu-arrow {
                image: url(arrow_down.png); /* You might need to provide a custom arrow image */
            }
            QToolButton::menu-arrow:open {
                image: url(arrow_up.png);
            }
            QToolButton { /* Style for buttons with text under icon */
                qproperty-toolButtonStyle: ToolButtonTextUnderIcon;
                padding: 5px;
            }
            QToolButton::hover {
                background-color: #E0E0E0;
            }
            QToolButton::pressed {
                background-color: #D0D0D0;
            }
            QToolButton:checked { /* For toggle buttons */
                background-color: #D0D0D0;
            }
            QToolButton:disabled {
                color: #AAAAAA;
            }
            QToolButton:!hover { /* Reset background for non-hovered state */
                background-color: transparent;
            }
            QToolButton:!pressed { /* Reset background for non-pressed state */
                background-color: transparent;
            }
            QToolButton:!checked { /* Reset background for non-checked state */
                background-color: transparent;
            }
            QToolButton {
                font-size: 10pt; /* Adjust font size if needed */
            }
            QToolButton::icon {
                width: 24px; /* Set icon width */
                height: 24px; /* Set icon height */
            }
            QToolButton {
                text-align: center; /* Center text */
            }
            QToolButton {
                padding-top: 5px; /* Space between icon and text */
                padding-bottom: 5px;
                padding-left: 5px;
                padding-right: 5px;
            }
            QToolButton {
                min-width: 60px; /* Minimum width for buttons to ensure text fits */
            }
            QToolButton {
                max-width: 80px; /* Maximum width to prevent overly wide buttons */
            }
            QToolButton {
                margin: 0px; /* Remove default margins */
            }
            QToolButton {
                border-radius: 5px; /* Slightly rounded corners for buttons */
            }
            QToolButton:hover {
                border-radius: 5px;
            }
            QToolButton:pressed {
                border-radius: 5px;
            }
            QToolButton:checked {
                border-radius: 5px;
            }
            QToolButton {
                qproperty-iconSize: 24px 24px; /* Ensure icon size is applied */
            }
        """)

    def initUI(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu('文件')
        self.recent_projects_menu = file_menu.addMenu('最近项目'); file_menu.addSeparator()
        settings_menu = menubar.addMenu('设置'); config_ai_action = QAction('配置AI模型...', self); config_ai_action.triggered.connect(self.show_ai_config_dialog); settings_menu.addAction(config_ai_action)

        # Create Toolbar
        toolbar = self.addToolBar('功能')
        toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)

        new_project_action = QAction(QApplication.style().standardIcon(QStyle.SP_FileIcon), '新建项目', self); new_project_action.triggered.connect(self.new_project); toolbar.addAction(new_project_action)
        open_project_action = QAction(QApplication.style().standardIcon(QStyle.SP_DirOpenIcon), '打开项目', self); open_project_action.triggered.connect(self.open_project); toolbar.addAction(open_project_action)
        toolbar.addSeparator()
        open_image_action = QAction(QApplication.style().standardIcon(QStyle.SP_MediaPlay), '打开图片', self); open_image_action.triggered.connect(self.open_image); toolbar.addAction(open_image_action)
        import_dir_action = QAction(QApplication.style().standardIcon(QStyle.SP_DirLinkIcon), "导入图片目录", self); import_dir_action.triggered.connect(self.import_directory_to_project); toolbar.addAction(import_dir_action)
        import_video_action = QAction(QApplication.style().standardIcon(QStyle.SP_MediaVolume), "导入视频", self); import_video_action.triggered.connect(self.import_video_for_processing); toolbar.addAction(import_video_action)
        toolbar.addSeparator()
        auto_detect_action = QAction(QApplication.style().standardIcon(QStyle.SP_DialogApplyButton), "一键自动标注", self); auto_detect_action.triggered.connect(self.run_auto_detection); toolbar.addAction(auto_detect_action)
        llm_detect_action = QAction(QApplication.style().standardIcon(QStyle.SP_ComputerIcon), "大模型标注", self); llm_detect_action.triggered.connect(self.run_llm_detection); toolbar.addAction(llm_detect_action)
        smart_label_action = QAction(QApplication.style().standardIcon(QStyle.SP_DialogHelpButton), "智能标签", self); smart_label_action.triggered.connect(self.run_smart_labeling); toolbar.addAction(smart_label_action)
        package_action = QAction(QApplication.style().standardIcon(QStyle.SP_DialogSaveButton), '打包项目', self); package_action.triggered.connect(self.package_project_as_zip); toolbar.addAction(package_action)

        self.scene = QGraphicsScene(); self.view = PhotoView(self.scene, self)
        main_layout = QVBoxLayout(); main_layout.setContentsMargins(0,0,0,0)
        self.stacked_widget = QWidget(); stacked_layout = QVBoxLayout(self.stacked_widget); stacked_layout.setContentsMargins(0,0,0,0)
        stacked_layout.addWidget(self.view); main_layout.addWidget(self.stacked_widget)
        central_widget = QWidget(); central_widget.setLayout(main_layout); self.setCentralWidget(central_widget)
        self.create_main_dock()

    def create_main_dock(self):
        self.main_dock = QDockWidget("项目与工具", self); self.addDockWidget(Qt.RightDockWidgetArea, self.main_dock)
        self.tab_widget = QTabWidget(); self.main_dock.setWidget(self.tab_widget)
        files_tab = QWidget(); files_layout = QVBoxLayout(files_tab)
        self.image_list_widget = QListWidget(); self.image_list_widget.currentItemChanged.connect(self.on_image_selected)
        files_layout.addWidget(QLabel("项目文件:")); files_layout.addWidget(self.image_list_widget)
        file_button_layout = QHBoxLayout()
        import_image_btn = QPushButton("导入图片"); import_image_btn.clicked.connect(self.import_images_to_project)
        delete_image_btn = QPushButton("删除图片"); delete_image_btn.clicked.connect(self.delete_selected_image)
        file_button_layout.addWidget(import_image_btn)
        file_button_layout.addWidget(delete_image_btn)
        files_layout.addLayout(file_button_layout)
        self.tab_widget.addTab(files_tab, "文件")
        labels_tab = QWidget(); labels_layout = QVBoxLayout(labels_tab)
        self.label_table_widget = QTableWidget(); self.label_table_widget.setColumnCount(2)
        self.label_table_widget.setHorizontalHeaderLabels(["标签", "置信度"])
        self.label_table_widget.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.label_table_widget.itemChanged.connect(self.on_label_threshold_changed)
        add_label_btn = QPushButton("添加"); add_label_btn.clicked.connect(self.add_label)
        delete_label_btn = QPushButton("删除"); delete_label_btn.clicked.connect(self.delete_label)
        import_labels_btn = QPushButton("导入"); import_labels_btn.clicked.connect(self.import_labels)
        export_labels_btn = QPushButton("导出"); export_labels_btn.clicked.connect(self.export_labels)
        labels_layout.addWidget(QLabel("项目标签与置信度:")); labels_layout.addWidget(self.label_table_widget)
        btn_layout = QHBoxLayout(); btn_layout.addWidget(add_label_btn); btn_layout.addWidget(delete_label_btn); btn_layout.addWidget(import_labels_btn); btn_layout.addWidget(export_labels_btn); labels_layout.addLayout(btn_layout)
        self.tab_widget.addTab(labels_tab, "标签")
        tools_tab = QWidget(); tools_layout = QVBoxLayout(tools_tab)
        tools_layout.addWidget(QLabel("智能工具:"))
        tools_layout.addStretch()
        self.tab_widget.addTab(tools_tab, "工具")

    def export_yolo_v8(self, silent=False):
        if not self.current_project_path: 
            if not silent: QMessageBox.warning(self, "提示", "请先打开一个项目才能导出。"); 
            return
        # This method now just saves the data.yaml, the individual txt files are saved on-the-fly
        try:
            label_names = list(self.labels.keys())
            yaml_path = os.path.join(self.current_project_path, 'data.yaml')
            yaml_data = {
                'path': os.path.abspath(self.current_project_path),
                'train': os.path.join('images', 'train'),
                'val': os.path.join('images', 'val'),
                'nc': len(label_names),
                'names': label_names
            }
            with open(yaml_path, 'w', encoding='utf-8') as f: yaml.dump(yaml_data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
            if not silent: QMessageBox.information(self, "成功", f"YOLOv8 配置文件 data.yaml 已更新。")
        except Exception as e: 
            if not silent: QMessageBox.critical(self, "导出失败", str(e))

    def import_video_for_processing(self):
        if not self.current_project_path: QMessageBox.warning(self, "提示", "请先新建或打开一个项目。"); return
        if not self.labels: QMessageBox.warning(self, "提示", "项目中没有标签。请先在“标签”选项卡中添加至少一个标签。"); return
        video_path, _ = QFileDialog.getOpenFileName(self, "选择要处理的视频", "", "视频文件 (*.mp4 *.avi *.mov *.mkv)");
        if not video_path: return

        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        state_file = os.path.join(self.current_project_path, ".video_processing_state", f"{video_basename}.json")
        resume_frame = 0; resume_saved_count = 0

        if os.path.exists(state_file):
            reply = QMessageBox.question(self, "继续处理视频", "检测到上次未完成的视频处理任务，是否从上次中断处继续？",
                                         QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.Yes)
            if reply == QMessageBox.Cancel: return
            if reply == QMessageBox.Yes:
                try:
                    with open(state_file, 'r') as f: state = json.load(f)
                    resume_frame = state.get("current_frame", 0)
                    resume_saved_count = state.get("saved_count", 0)
                    QMessageBox.information(self, "继续处理", f"将从第 {resume_frame} 帧开始，已保存 {resume_saved_count} 帧。")
                except Exception as e: QMessageBox.warning(self, "错误", f"加载断点信息失败: {e}\n将从头开始处理。")

        dialog = VideoProcessingDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            frame_skip = dialog.get_frame_skip()
            self.run_video_processing(video_path, frame_skip, resume_frame, resume_saved_count)

    def run_video_processing(self, video_path, frame_skip, resume_frame=0, resume_saved_count=0):
        self.video_progress_dialog = QProgressDialog("准备开始处理视频...", "取消", 0, 100, self)
        self.video_progress_dialog.setWindowTitle("视频处理进度"); self.video_progress_dialog.setWindowModality(Qt.WindowModal)
        self.video_progress_dialog.canceled.connect(self.cancel_video_processing)
        self.video_worker = VideoProcessWorker(video_path, self.current_project_path, self.labels, self.label_confidence_thresholds, frame_skip, resume_frame, resume_saved_count)
        self.video_worker.progress.connect(self.update_video_progress)
        self.video_worker.finished.connect(self.finish_video_processing)
        self.video_worker.error.connect(self.handle_ai_error)
        self.video_worker.start(); self.video_progress_dialog.show()

    def update_video_progress(self, value, total, message):
        self.video_progress_dialog.setMaximum(total); self.video_progress_dialog.setValue(value)
        self.video_progress_dialog.setLabelText(message)

    def finish_video_processing(self, message):
        self.video_progress_dialog.close(); QMessageBox.information(self, "处理完成", message)
        self.update_project_image_list()

    def cancel_video_processing(self):
        if hasattr(self, 'video_worker') and self.video_worker.isRunning(): self.video_worker.requestInterruption()

    def package_project_as_zip(self):
        if not self.current_project_path: QMessageBox.warning(self, "提示", "请先打开一个项目才能打包。"); return
        self.export_yolo_v8(silent=True)
        save_path, _ = QFileDialog.getSaveFileName(self, "保存项目ZIP包", f"{self.current_project_name}.zip", "ZIP压缩包 (*.zip)")
        if not save_path: return
        try:
            with zipfile.ZipFile(save_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                yaml_path = os.path.join(self.current_project_path, 'data.yaml')
                if os.path.exists(yaml_path): zf.write(yaml_path, 'data.yaml')
                for folder_name in ['images', 'labels']:
                    full_path = os.path.join(self.current_project_path, folder_name)
                    if os.path.exists(full_path):
                        for root, _, files in os.walk(full_path):
                            for file in files:
                                file_path = os.path.join(root, file); arcname = os.path.relpath(file_path, self.current_project_path)
                                zf.write(file_path, arcname)
            QMessageBox.information(self, "成功", f"项目已成功打包到: {save_path}")
        except Exception as e: QMessageBox.critical(self, "打包失败", f"创建ZIP文件时出错: {e}")

    def open_project(self, project_path=None):
        if not project_path:
            project_path = QFileDialog.getExistingDirectory(self, "选择项目目录")
            if not project_path: return
        if not os.path.exists(os.path.join(project_path, PROJECT_CONFIG_FILE)): QMessageBox.warning(self, "警告", f"所选目录不是一个有效的项目目录。\n\n缺少项目识别文件: '{PROJECT_CONFIG_FILE}'。"); return
        try:
            self.current_project_path = project_path; self.current_project_name = os.path.basename(project_path)
            self.add_recent_project(project_path)
            with open(os.path.join(project_path, PROJECT_CONFIG_FILE), 'r') as f: project_config = json.load(f)
            self.labels = {}
            for label_name, color_rgb_list in project_config.get("labels", {}).items():
                try: self.labels[label_name] = QColor(*color_rgb_list)
                except Exception as e: print(f"Error converting color for label '{label_name}': {e}. Skipping.")
            self.label_confidence_thresholds = project_config.get("label_confidence_thresholds", {})
            self.update_label_table()
            self.update_project_image_list()
            self.last_opened_project_image = project_config.get("last_opened_image", None)
            self.statusBar().showMessage(f"项目 '{self.current_project_name}' 已打开。", 3000)
            self.image_path, self.pixmap, self.annotations = None, None, []
            self.redraw_annotations()
            if self.last_opened_project_image and self.last_opened_project_image in self.project_image_files: self.open_image(os.path.join(self.current_project_path, "images", self.last_opened_project_image))
            elif self.project_image_files: self.open_image(os.path.join(self.current_project_path, "images", self.project_image_files[0]))
        except Exception as e: QMessageBox.critical(self, "错误", f"打开项目失败: {e}"); self.current_project_path = None

    def save_project_config(self):
        if not self.current_project_path: return
        project_config = {
            "project_name": self.current_project_name,
            "last_opened_image": os.path.basename(self.image_path) if self.image_path else None,
            "labels": {name: color.getRgb() for name, color in self.labels.items()},
            "label_confidence_thresholds": self.label_confidence_thresholds
        }
        try:
            with open(os.path.join(self.current_project_path, PROJECT_CONFIG_FILE), 'w') as f: json.dump(project_config, f, indent=4)
        except Exception as e: print(f"保存项目配置文件失败: {e}")

    def run_auto_detection(self):
        if not self.image_path: QMessageBox.warning(self, "提示", "请先打开一张图片。"); return
        custom_labels = list(self.labels.keys())
        if not custom_labels: QMessageBox.warning(self, "提示", "没有可检测的标签。请先在右侧添加至少一个标签。"); return
        self.progress_dialog = QProgressDialog("正在使用YOLO-World进行高精度标注...", "取消", 0, 0, self)
        self.progress_dialog.setWindowModality(Qt.WindowModal); self.progress_dialog.show()
        self.yolo_worker = YoloDetectWorker(self.image_path, custom_labels, self.label_confidence_thresholds)
        self.yolo_worker.finished.connect(self.handle_auto_detection_success); self.yolo_worker.error.connect(self.handle_ai_error); self.yolo_worker.start()

    def run_llm_detection(self):
        if not self.image_path: QMessageBox.warning(self, "提示", "请先打开一张图片。"); return
        if not self.ai_api_url or not self.ai_model_name: QMessageBox.warning(self, "提示", "AI模型未配置。请在“设置”->“配置AI模型”中设置"); return

        user_prompt, ok = QInputDialog.getText(self, '大模型标注', '请输入您想检测的物体，用逗号分隔 (例如: “人,车,车牌”):')
        if not (ok and user_prompt and user_prompt.strip()): return

        try:
            # Translate Chinese labels to English
            translation_prompt = f"Translate the following comma-separated object detection labels from Chinese to English. Output ONLY the comma-separated English labels, nothing else. For example, input '猫,狗' should output 'cat,dog'. Input: {user_prompt}"
            translation_response = self.call_llm_for_text(translation_prompt)
            translated_labels = translation_response.get("response", "").strip()
            if not translated_labels or any(c in translated_labels for c in '，。；：'): # Basic check for non-English output
                 QMessageBox.warning(self, "翻译失败", "无法将标签翻译成英文或翻译结果无效。将使用原始输入。")
                 translated_labels = user_prompt
            else:
                print(f"Translated labels to: {translated_labels}")
        except Exception as e:
            QMessageBox.warning(self, "翻译失败", f"将标签翻译成英文时出错: {e}\n将使用原始输入。")
            translated_labels = user_prompt

        system_prompt = f'''
You are an object detection API endpoint. Your task is to analyze the provided image and locate objects based on the user's query.
Your output MUST be ONLY a list of detections in the specified format, with each detection on a new line. Do not include any other text, explanations, or apologies.

Output format:
[box: (x_min, y_min, x_max, y_max), label: 'label_name']

Coordinates are in pixels, with (0,0) at the top-left corner.

User query: "Find all instances of: {translated_labels}"
Image: [Image data is provided]

Begin output.
'''

        self.progress_dialog = QProgressDialog("正在调用大模型进行标注...", "取消", 0, 0, self)
        self.progress_dialog.setWindowModality(Qt.WindowModal); self.progress_dialog.show()
        self.llm_worker = LLMDetectWorker(self.image_path, self.call_llm_api, system_prompt)
        self.llm_worker.finished.connect(self.handle_auto_detection_success) # Can reuse the same handler as YOLO
        self.llm_worker.error.connect(self.handle_ai_error)
        self.llm_worker.start()

    def handle_auto_detection_success(self, detections):
        if hasattr(self, 'progress_dialog'): self.progress_dialog.close()
        if not detections: self.statusBar().showMessage("未检测到任何物体。", 3000); return
        self.statusBar().showMessage(f"成功检测到 {len(detections)} 个物体!", 4000)
        self.annotations.clear()
        for det in detections:
            label = det['label']; self.add_label(label, select_after_add=False)
            self.annotations.append({
                "label": label, "x_min": det['rect'].x(), "y_min": det['rect'].y(), 
                "x_max": det['rect'].x() + det['rect'].width(), "y_max": det['rect'].y() + det['rect'].height(),
                "confidence": det.get('confidence', 1.0)
            })
        self.redraw_annotations(); self.save_annotations_for_current_image()

    def run_smart_labeling(self):
        if not self.image_path: QMessageBox.warning(self, "提示", "请先打开一张图片。"); return
        selected_items = self.scene.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "提示", "请先选择一个已标注的对象作为智能标签的参考。"); return
        
        # Get the label of the first selected item
        reference_label = None
        for item in selected_items:
            if isinstance(item, EditableRectItem):
                reference_label = item.annotation_ref['label']
                break
        
        if not reference_label:
            QMessageBox.warning(self, "提示", "请选择一个有效的已标注对象。"); return

        QMessageBox.information(self, "智能标签", f"将尝试智能标注所有 '{reference_label}' 对象。")

        # Run YOLO detection for the specific label
        custom_labels = [reference_label]
        self.progress_dialog = QProgressDialog(f"正在智能标注 '{reference_label}' 对象...", "取消", 0, 0, self)
        self.progress_dialog.setWindowModality(Qt.WindowModal); self.progress_dialog.show()
        self.yolo_worker = YoloDetectWorker(self.image_path, custom_labels, self.label_confidence_thresholds)
        self.yolo_worker.finished.connect(self.handle_smart_labeling_success); self.yolo_worker.error.connect(self.handle_ai_error); self.yolo_worker.start()

    def handle_smart_labeling_success(self, detections):
        if hasattr(self, 'progress_dialog'): self.progress_dialog.close()
        if not detections: self.statusBar().showMessage("未检测到任何新的同类物体。", 3000); return
        
        # Add new detections, avoiding duplicates with existing annotations
        existing_rects = [QRectF(ann['x_min'], ann['y_min'], ann['x_max'] - ann['x_min'], ann['y_max'] - ann['y_min']) for ann in self.annotations]
        new_annotations_count = 0
        for det in detections:
            label = det['label']
            rect = det['rect']
            confidence = det.get('confidence', 1.0)
            
            # Check for overlap with existing annotations to avoid duplicates
            is_duplicate = False
            for existing_rect in existing_rects:
                if existing_rect.intersects(rect) and existing_rect.contains(rect.center()): # Simple overlap check
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                self.annotations.append({
                    "label": label, "x_min": rect.x(), "y_min": rect.y(), 
                    "x_max": rect.x() + rect.width(), "y_max": rect.y() + rect.height(),
                    "confidence": confidence
                })
                new_annotations_count += 1
        
        if new_annotations_count > 0:
            self.statusBar().showMessage(f"智能标签完成！新增 {new_annotations_count} 个 '{detections[0]['label']}' 对象。", 5000)
            self.redraw_annotations()
            self.save_annotations_for_current_image()
        else:
            self.statusBar().showMessage("未检测到任何新的同类物体。", 3000)

    def open_image(self, relative_file_path=None):
        if not self.current_project_path: QMessageBox.warning(self, "提示", "请先新建或打开一个项目。"); return
        
        if not relative_file_path:
            # If no relative_file_path is provided, open a dialog to select from images/train or images/val
            dialog_path = os.path.join(self.current_project_path, "images")
            full_file_path, _ = QFileDialog.getOpenFileName(self, "打开项目图片", dialog_path, "图片文件 (*.png *.jpg *.jpeg *.bmp)")
            if not full_file_path: return
            relative_file_path = os.path.relpath(full_file_path, os.path.join(self.current_project_path, "images"))

        self.image_path = os.path.join(self.current_project_path, "images", relative_file_path)
        self.pixmap = QPixmap(self.image_path)
        if self.pixmap.isNull(): QMessageBox.critical(self, "错误", "无法加载图片文件。"); self.image_path = self.pixmap = None; return
        
        self.last_opened_project_image = relative_file_path; self.save_project_config()
        self.annotations, self.last_added_annotation = [], None
        self.load_annotations_for_current_image(); self.redraw_annotations()

    def load_annotations_for_current_image(self):
        if not self.image_path or not self.current_project_path: self.annotations = []; return
        
        # Determine the correct labels subdirectory (train/val)
        relative_image_path = os.path.relpath(self.image_path, os.path.join(self.current_project_path, "images"))
        image_subdir = os.path.dirname(relative_image_path)
        image_basename = os.path.splitext(os.path.basename(self.image_path))[0]

        labels_dir = os.path.join(self.current_project_path, "labels", image_subdir)
        label_file_path = os.path.join(labels_dir, image_basename + '.txt')
        self.annotations = []
        if os.path.exists(label_file_path):
            img_w, img_h = self.pixmap.width(), self.pixmap.height(); label_names = list(self.labels.keys())
            with open(label_file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split(' ')
                    if len(parts) == 5:
                        class_index, x_center, y_center, width, height = map(float, parts)
                        if int(class_index) < len(label_names):
                            label = label_names[int(class_index)]
                            x_min = (x_center - width / 2) * img_w; y_min = (y_center - height / 2) * img_h
                            x_max = (x_center + width / 2) * img_w; y_max = (y_center + height / 2) * img_h
                            self.annotations.append({"label": label, "x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max, "confidence": 1.0})

    def save_annotations_for_current_image(self):
        if not self.image_path or not self.current_project_path: return
        
        # Determine the correct labels subdirectory (train/val)
        relative_image_path = os.path.relpath(self.image_path, os.path.join(self.current_project_path, "images"))
        image_subdir = os.path.dirname(relative_image_path)
        image_basename = os.path.splitext(os.path.basename(self.image_path))[0]

        labels_dir = os.path.join(self.current_project_path, "labels", image_subdir)
        os.makedirs(labels_dir, exist_ok=True)
        label_file_path = os.path.join(labels_dir, image_basename + '.txt')
        if not self.annotations:
            if os.path.exists(label_file_path): os.remove(label_file_path)
            return
        img_w, img_h = self.pixmap.width(), self.pixmap.height(); label_names = list(self.labels.keys())
        with open(label_file_path, 'w', encoding='utf-8') as f:
            for ann in self.annotations:
                if ann['label'] not in label_names: continue
                class_index = label_names.index(ann['label'])
                x_min, y_min, x_max, y_max = ann['x_min'], ann['y_min'], ann['x_max'], ann['y_max']
                x_center = ((x_min + x_max) / 2) / img_w; y_center = ((y_min + y_max) / 2) / img_h
                width = (x_max - x_min) / img_w; height = (y_max - y_min) / img_h
                f.write(f"{class_index} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

    def redraw_annotations(self):
        self.scene.clear()
        if not self.pixmap: return
        self.scene.addPixmap(self.pixmap)
        for annotation in self.annotations: self.add_annotation_to_scene(annotation)
        self.view.fitInView(self.scene.itemsBoundingRect(), Qt.KeepAspectRatio)

    def add_annotation(self, rect, label=None):
        label_to_add = label if label else self.current_label
        if not label_to_add:
            label_name, ok = QInputDialog.getText(self, '输入标签', '未选择标签，请输入此标注的名称:')
            if ok and label_name and label_name.strip(): label_to_add = label_name.strip().lower(); self.add_label(label_to_add, select_after_add=False)
            else: self.statusBar().showMessage("操作已取消。", 3000); return
        annotation_data = {"label": label_to_add, "x_min": rect.x(), "y_min": rect.y(), "x_max": rect.x() + rect.width(), "y_max": rect.y() + rect.height(), "confidence": 1.0}
        self.annotations.append(annotation_data); self.last_added_annotation = annotation_data
        self.add_annotation_to_scene(annotation_data); self.save_annotations_for_current_image()

    def add_annotation_to_scene(self, annotation_data):
        label = annotation_data['label']; rect = QRectF(annotation_data['x_min'], annotation_data['y_min'], annotation_data['x_max'] - annotation_data['x_min'], annotation_data['y_max'] - annotation_data['y_min'])
        confidence = annotation_data.get('confidence', 1.0); display_text = f"{label} ({confidence:.2f})"; color = self.labels.get(label, QColor(0,0,0))
        rect_item = EditableRectItem(rect, annotation_data); rect_item.setPen(QPen(color, 2, Qt.SolidLine)); rect_item.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 30))); self.scene.addItem(rect_item)
        text_item = QGraphicsSimpleTextItem(display_text, rect_item); text_item.setPos(rect.topLeft() + QPointF(2, 2)); text_item.setBrush(color); text_item.setPen(QPen(QColor("white")))
        font = self.font(); font.setPointSize(10); font.setBold(True); text_item.setFont(font); rect_item.text_item = text_item

    def update_label_for_rect(self, rect_item):
        new_label = rect_item.annotation_ref['label']; new_confidence = rect_item.annotation_ref.get('confidence', 1.0); new_color = self.labels.get(new_label, QColor(0,0,0))
        rect_item.setPen(QPen(new_color, 2, Qt.SolidLine)); rect_item.setBrush(QBrush(QColor(new_color.red(), new_color.green(), new_color.blue(), 30)))
        if hasattr(rect_item, 'text_item'): rect_item.text_item.setText(f"{new_label} ({new_confidence:.2f})"); rect_item.text_item.setBrush(new_color)

    def handle_ai_error(self, error_message):
        if hasattr(self, 'progress_dialog') and self.progress_dialog.isVisible(): self.progress_dialog.close()
        if hasattr(self, 'video_progress_dialog') and self.video_progress_dialog.isVisible(): self.video_progress_dialog.close()
        self.statusBar().showMessage("AI操作失败。", 3000)
        msg_box = QMessageBox(self); msg_box.setIcon(QMessageBox.Critical); msg_box.setWindowTitle("AI错误"); msg_box.setText(f"操作失败: {error_message}"); msg_box.exec_()

    def new_project(self):
        project_dir = QFileDialog.getExistingDirectory(self, "选择项目保存目录");
        if not project_dir: return
        project_name, ok = QInputDialog.getText(self, '新建项目', '请输入项目名称:')
        if not (ok and project_name): return
        new_project_path = os.path.join(project_dir, project_name)
        if os.path.exists(new_project_path): QMessageBox.warning(self, "警告", "项目已存在，请选择其他名称或目录。"); return
        try:
            os.makedirs(os.path.join(new_project_path, "images", "train"), exist_ok=True)
            os.makedirs(os.path.join(new_project_path, "images", "val"), exist_ok=True)
            os.makedirs(os.path.join(new_project_path, "labels", "train"), exist_ok=True)
            os.makedirs(os.path.join(new_project_path, "labels", "val"), exist_ok=True)
            with open(os.path.join(new_project_path, PROJECT_CONFIG_FILE), 'w') as f: json.dump({"project_name": project_name, "labels": {}, "label_confidence_thresholds": {}}, f, indent=4)
            self.open_project(new_project_path); QMessageBox.information(self, "成功", f"项目 '{project_name}' 创建成功！")
        except Exception as e: QMessageBox.critical(self, "错误", f"创建项目失败: {e}")

    def add_label(self, label_name=None, select_after_add=True):
        if not label_name:
            label_name, ok = QInputDialog.getText(self, '添加新标签', '请输入标签名称:')
            if not (ok and label_name): return False
        label_name = label_name.strip().lower()
        if label_name in self.labels:
            if select_after_add: self.label_table_widget.setCurrentCell(list(self.labels.keys()).index(label_name), 0)
            return True
        color = COLOR_PALETTE[self.color_index_counter % len(COLOR_PALETTE)]; self.labels[label_name] = color; self.color_index_counter += 1
        self.update_label_table()
        if select_after_add: self.label_table_widget.setCurrentCell(self.label_table_widget.rowCount() - 1, 0)
        self.save_project_config(); return True

    def delete_annotations(self, annotations_to_delete):
        if not annotations_to_delete: return
        self.annotations = [ann for ann in self.annotations if ann not in annotations_to_delete]
        self.redraw_annotations()
        self.save_annotations_for_current_image()

    def delete_selected_annotations(self):
        selected_items = self.scene.selectedItems()
        if not selected_items: return
        annotations_to_delete = [item.annotation_ref for item in selected_items if isinstance(item, EditableRectItem)]
        self.delete_annotations(annotations_to_delete)

    def delete_label(self):
        selected_rows = sorted(list(set(index.row() for index in self.label_table_widget.selectedIndexes())), reverse=True)
        if not selected_rows: QMessageBox.warning(self, "提示", "请先在表格中选择要删除的标签行。"); return
        
        for row in selected_rows:
            label_name = self.label_table_widget.item(row, 0).text()
            if QMessageBox.question(self, "确认删除", f"确定要删除标签 '{label_name}' 吗?\n这也会删除所有使用该标签的标注。", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
                del self.labels[label_name]
                if label_name in self.label_confidence_thresholds: del self.label_confidence_thresholds[label_name]
                self.annotations = [ann for ann in self.annotations if ann['label'] != label_name]
        
        self.update_label_table()
        self.redraw_annotations()
        self.save_annotations_for_current_image()
        self.save_project_config()

    def import_labels(self):
        if not self.current_project_path: QMessageBox.warning(self, "提示", "请先打开一个项目。"); return
        file_path, _ = QFileDialog.getOpenFileName(self, "导入标签文件", "", "文本文件 (*.txt)")
        if not file_path: return
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    label_name = line.strip().lower()
                    if label_name and label_name not in self.labels:
                        self.add_label(label_name, select_after_add=False)
            self.update_label_table()
            self.save_project_config()
            QMessageBox.information(self, "成功", "标签导入成功。");
        except Exception as e: QMessageBox.critical(self, "导入失败", f"导入标签时出错: {e}")

    def export_labels(self):
        if not self.labels: QMessageBox.warning(self, "提示", "项目中没有标签可以导出。"); return
        file_path, _ = QFileDialog.getSaveFileName(self, "导出标签文件", "labels.txt", "文本文件 (*.txt)")
        if not file_path: return
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                for label_name in self.labels.keys():
                    f.write(f"{label_name}\n")
            QMessageBox.information(self, "成功", f"标签已成功导出到: {file_path}")
        except Exception as e: QMessageBox.critical(self, "导出失败", f"导出标签时出错: {e}")

    def delete_selected_image(self):
        selected_items = self.image_list_widget.selectedItems()
        if not selected_items: QMessageBox.warning(self, "提示", "请先在文件列表中选择要删除的图片。"); return
        
        confirm_msg = f"确定要删除选中的 {len(selected_items)} 张图片及其对应的标注文件吗？\n此操作不可恢复。"
        reply = QMessageBox.question(self, "确认删除", confirm_msg, QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.No: return

        deleted_count = 0
        errors = []
        for item in selected_items:
            relative_image_path = item.text()
            try:
                image_path = os.path.join(self.current_project_path, "images", relative_image_path)
                image_basename = os.path.splitext(os.path.basename(relative_image_path))[0]
                image_subdir = os.path.dirname(relative_image_path)
                label_path = os.path.join(self.current_project_path, "labels", image_subdir, image_basename + '.txt')

                if os.path.exists(image_path): os.remove(image_path)
                if os.path.exists(label_path): os.remove(label_path)
                deleted_count += 1
            except Exception as e: 
                errors.append(f"删除文件 {relative_image_path} 时出错: {e}")

        if errors:
            QMessageBox.warning(self, "删除过程中出现错误", "\n".join(errors))

        if deleted_count > 0:
            QMessageBox.information(self, "删除成功", f"成功删除 {deleted_count} 张图片及其标注。");
            self.update_project_image_list()
            # If the deleted image was the currently displayed one, clear the view
            if self.image_path and os.path.basename(self.image_path) in [os.path.basename(i.text()) for i in selected_items]:
                self.scene.clear(); self.image_path = None; self.pixmap = None

    def on_label_selected(self, current, previous):
        if self.label_table_widget.currentItem():
            self.current_label = self.label_table_widget.item(self.label_table_widget.currentItem().row(), 0).text()
        else: self.current_label = None

    def on_label_threshold_changed(self, item):
        if item.column() == 1:
            row = item.row()
            label_name = self.label_table_widget.item(row, 0).text()
            try:
                new_threshold = float(item.text())
                self.label_confidence_thresholds[label_name] = max(0.0, min(1.0, new_threshold))
            except (ValueError, TypeError):
                # Revert to old value if input is invalid
                old_threshold = self.label_confidence_thresholds.get(label_name, 0.1)
                item.setText(str(old_threshold))
                return
            self.save_project_config()

    def update_label_table(self):
        self.label_table_widget.blockSignals(True)
        self.label_table_widget.setRowCount(0)
        for label_name, color in self.labels.items():
            row_position = self.label_table_widget.rowCount()
            self.label_table_widget.insertRow(row_position)
            
            label_item = QTableWidgetItem(label_name)
            label_item.setForeground(QBrush(color))
            label_item.setFlags(label_item.flags() & ~Qt.ItemIsEditable)
            self.label_table_widget.setItem(row_position, 0, label_item)

            threshold = self.label_confidence_thresholds.get(label_name, 0.1)
            threshold_item = QTableWidgetItem(str(threshold))
            self.label_table_widget.setItem(row_position, 1, threshold_item)
        self.label_table_widget.blockSignals(False)

    def on_image_selected(self, current, previous):
        if current and self.current_project_path: self.open_image(current.text())

    def update_project_image_list(self):
        self.image_list_widget.clear()
        if self.current_project_path:
            train_images_dir = os.path.join(self.current_project_path, "images", "train")
            val_images_dir = os.path.join(self.current_project_path, "images", "val")
            self.project_image_files = []
            if os.path.exists(train_images_dir):
                self.project_image_files.extend([os.path.join("train", f) for f in os.listdir(train_images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
            if os.path.exists(val_images_dir):
                self.project_image_files.extend([os.path.join("val", f) for f in os.listdir(val_images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
            self.project_image_files.sort()
            self.image_list_widget.addItems(self.project_image_files)

    def load_config(self):
        try:
            if os.path.exists(CONFIG_FILE):
                with open(CONFIG_FILE, 'r') as f: config = json.load(f)
                self.ai_api_url = config.get("api_url", ""); self.ai_model_name = config.get("model_name", "")
                self.recent_projects = config.get("recent_projects", []); self.last_project_path = config.get("last_project_path", None)
            else: self.ai_api_url, self.ai_model_name, self.recent_projects, self.last_project_path = "", "", [], None
        except Exception as e: self.ai_api_url, self.ai_model_name, self.recent_projects, self.last_project_path = "", "", [], None; print(f"加载全局配置文件失败: {e}")

    def save_config(self):
        config = {"api_url": self.ai_api_url, "model_name": self.ai_model_name, "recent_projects": self.recent_projects, "last_project_path": self.current_project_path}
        try:
            with open(CONFIG_FILE, 'w') as f: json.dump(config, f, indent=4)
        except Exception as e: print(f"保存全局配置文件失败: {e}")

    def show_ai_config_dialog(self):
        dialog = AiConfigDialog(self); dialog.set_values(self.ai_api_url, self.ai_model_name)
        if dialog.exec_() == QDialog.Accepted:
            self.ai_api_url, self.ai_model_name = dialog.get_values(); self.save_config()
            self.statusBar().showMessage("AI配置已更新并保存。", 3000)

    def open_last_project_on_startup(self):
        if self.last_project_path and os.path.exists(self.last_project_path): self.open_project(self.last_project_path)
        self.update_recent_projects_menu()

    def update_recent_projects_menu(self):
        self.recent_projects_menu.clear()
        if not self.recent_projects: self.recent_projects_menu.addAction(QAction("无最近项目", self)); self.recent_projects_menu.actions()[0].setEnabled(False); return
        for project_path in self.recent_projects:
            if os.path.exists(project_path):
                action = QAction(os.path.basename(project_path), self)
                action.triggered.connect(lambda checked, path=project_path: self.open_project(path)); self.recent_projects_menu.addAction(action)

    def add_recent_project(self, project_path):
        if project_path in self.recent_projects: self.recent_projects.remove(project_path)
        self.recent_projects.insert(0, project_path); self.recent_projects = self.recent_projects[:10]
        self.save_config(); self.update_recent_projects_menu()

    def import_images_to_project(self):
        if not self.current_project_path: QMessageBox.warning(self, "提示", "请先新建或打开一个项目。"); return
        file_paths, _ = QFileDialog.getOpenFileNames(self, "选择要导入的图片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp)")
        if not file_paths: return
        self.run_import_worker(file_paths)

    def import_directory_to_project(self):
        if not self.current_project_path: QMessageBox.warning(self, "提示", "请先新建或打开一个项目。"); return
        source_dir = QFileDialog.getExistingDirectory(self, "选择要导入的图片目录")
        if not source_dir: return
        file_paths = []
        for root, _, files in os.walk(source_dir):
            for file_name in files:
                if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    file_paths.append(os.path.join(root, file_name))
        if file_paths:
            self.run_import_worker(file_paths)
        else:
            QMessageBox.information(self, "提示", "所选目录中没有找到支持的图片文件。")

    def run_import_worker(self, file_paths):
        self.import_progress_dialog = QProgressDialog("准备开始导入图片...", "取消", 0, len(file_paths), self)
        self.import_progress_dialog.setWindowTitle("图片导入进度"); self.import_progress_dialog.setWindowModality(Qt.WindowModal)
        self.import_progress_dialog.canceled.connect(self.cancel_import_worker)
        self.import_worker = ImportImageWorker(file_paths, self.current_project_path)
        self.import_worker.progress.connect(self.update_import_progress)
        self.import_worker.finished.connect(self.finish_import_worker)
        self.import_worker.error.connect(self.handle_ai_error) # Can reuse the same error handler
        self.import_worker.start(); self.import_progress_dialog.show()

    """    def call_llm_api(self, image_path, prompt_text):
        import requests, base64, json
        if not self.ai_api_url or not self.ai_model_name:
            raise ValueError("AI API URL 或模型名称未配置。请在“设置”->“配置AI模型”中设置。")
        
        try:
            with open(image_path, "rb") as f:
                image_data = base64.b64encode(f.read()).decode('utf-8')

            payload = {
                "model": self.ai_model_name,
                "prompt": prompt_text,
                "images": [image_data],
                "stream": False
            }
            
            print("--- Sending Payload to LLM API ---")
            debug_payload = payload.copy()
            debug_payload['images'] = [debug_payload['images'][0][:80] + '...'] if debug_payload['images'] else []
            print(json.dumps(debug_payload, indent=2, ensure_ascii=False))
            print("------------------------------------")

            response = requests.post(self.ai_api_url, json=payload, timeout=60)
            response.raise_for_status() # Raise an exception for bad status codes
            return response.json()
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"调用AI API失败: {e}")
        except Exception as e:
            raise RuntimeError(f"处理AI请求时出错: {e}")

    def call_llm_for_text(self, prompt_text):
        import requests, json
        if not self.ai_api_url or not self.ai_model_name:
            raise ValueError("AI API URL 或模型名称未配置。")
        
        try:
            # This payload is for text-only generation, assuming Ollama API
            payload = {
                "model": self.ai_model_name,
                "prompt": prompt_text,
                "stream": False
            }
            print(f"--- Sending Text Prompt to LLM API: {prompt_text[:100]}... ---")
            response = requests.post(self.ai_api_url, json=payload, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"调用文本LLM API失败: {e}")
        except Exception as e:
            raise RuntimeError(f"处理文本AI请求时出错: {e}")""

    def update_import_progress(self, value, total, message):
        self.import_progress_dialog.setMaximum(total); self.import_progress_dialog.setValue(value)
        self.import_progress_dialog.setLabelText(message)

    def finish_import_worker(self, message):
        self.import_progress_dialog.close(); QMessageBox.information(self, "导入完成", message)
        self.update_project_image_list()

    def cancel_import_worker(self):
        if hasattr(self, 'import_worker') and self.import_worker.isRunning(): self.import_worker.requestInterruption()

if __name__ == '__main__':
    try:
        import yaml, requests, cv2, zipfile, ultralytics
    except ImportError as e:
        missing_lib = str(e).split(" ")[-1].replace("'", "")
        print(f"错误: 缺少必要的库 '{missing_lib}'。请先使用 'pip install opencv-python PyYAML requests ultralytics' 安装它。")
        sys.exit(1)
    app = QApplication(sys.argv)
    main_win = AnnotationApp()
    main_win.show()
    sys.exit(app.exec_())
# -*- coding: utf-8 -*-
"""
GOD'S EYE 3D STUDIO - V3 foundation
Editable 2.5D height-field relief editor for Windows.
This is not a full 3D sculpting/CAM system and does not generate G-code.
"""
import sys, os, json, zipfile, io
import trimesh
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageFilter
from engines.geometry import (GeometryConfig, GeometryEngine, enhance_height_field, MidasSmallOnnxEstimator, DepthModelUnavailable, analyze_surface)
from engine_core.integration import EngineCoordinator
from engine_core.shared_project import SharedProjectState
from engines.ai.triposr_engine import TripoSRONNXEngine, TripoSRUnavailable
from PySide6.QtCore import Qt, QPoint, QThread, Signal
from PySide6.QtGui import QPixmap, QImage, QPainter, QPen, QColor
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PySide6.QtWidgets import QDialog, QSizePolicy
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QFormLayout, QDoubleSpinBox, QSpinBox,
    QComboBox, QMessageBox, QSlider, QGroupBox, QScrollArea, QProgressDialog,
    QInputDialog, QLineEdit
)

APP_NAME = "GOD'S EYE 3D STUDIO"
VERSION = "3.1.0"

class ReliefCanvas(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.owner = parent
        self.setMinimumSize(500, 360)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background:#101820;border:1px solid #31516b;color:#9bb2c8;")
        self.setText("تصویر را باز کنید")
        self.setMouseTracking(True)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.owner:
            self.owner._snapshot()
            self.owner.paint_at(event.position().x(), event.position().y())

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton and self.owner:
            self.owner.paint_at(event.position().x(), event.position().y())

class Relief3DDialog(QDialog):
    """Studio-style interactive relief viewport; physical XY dimensions, readable Z exaggeration."""
    def __init__(self, height_field, config, parent=None):
        super().__init__(parent)
        self.setWindowTitle("GOD'S EYE | کارگاه نمایش سه‌بعدی")
        self.resize(1180, 820)
        self.setStyleSheet("""
            QDialog { background:#151b22; color:#e8edf2; }
            QLabel { color:#dce5ed; }
            QComboBox { background:#26323e; color:#f2f5f8; padding:7px; border:1px solid #536575; }
        """)
        root = QVBoxLayout(self)
        header = QHBoxLayout()
        heading = QLabel("RELIEF STUDIO  |  پیش‌نمایش هندسه")
        heading.setStyleSheet("font-size:15pt;font-weight:600;color:#f1f5f9;padding:5px;")
        header.addWidget(heading)
        header.addStretch(1)
        header.addWidget(QLabel("جنس نمایش:"))
        self.material = QComboBox()
        self.material.addItem("سنگ مرمر", "marble")
        self.material.addItem("گرانیت", "granite")
        self.material.addItem("سنگ روشن", "light")
        self.material.currentIndexChanged.connect(self._redraw)
        header.addWidget(self.material)
        header.addWidget(QLabel("اغراق ارتفاع:"))
        self.exaggeration = QComboBox()
        self.exaggeration.addItem("واقعی", 1.0)
        self.exaggeration.addItem("۲ برابر", 2.0)
        self.exaggeration.addItem("۳ برابر", 3.0)
        # Start with a clearly visible relief preview; user can switch to true scale.
        self.exaggeration.setCurrentIndex(2)
        self.exaggeration.currentIndexChanged.connect(self._redraw)
        header.addWidget(self.exaggeration)
        root.addLayout(header)

        self.figure = Figure(figsize=(11, 7), dpi=90, facecolor="#151b22")
        self.canvas3d = FigureCanvasQTAgg(self.figure)
        self.canvas3d.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(NavigationToolbar2QT(self.canvas3d, self))
        root.addWidget(self.canvas3d, 1)
        footer = QLabel("چرخش: دکمه چپ ماوس  |  جابه‌جایی: دکمه راست  |  بزرگ‌نمایی: چرخ ماوس")
        footer.setStyleSheet("color:#aab8c5;padding:6px;")
        root.addWidget(footer)

        self.heights = np.asarray(height_field, dtype=np.float32)
        self.config = config
        self._redraw()

    def _redraw(self, *_):
        self.figure.clear()
        ax = self.figure.add_subplot(111, projection="3d")
        ax.set_facecolor("#151b22")
        h = self.heights
        # Bound rendering cost on older CPUs while retaining the source field for STL.
        max_side = 110
        step_r = max(1, int(np.ceil(h.shape[0] / max_side)))
        step_c = max(1, int(np.ceil(h.shape[1] / max_side)))
        h = h[::step_r, ::step_c]
        if h[-1, -1] != self.heights[-1, -1]:
            h = np.vstack([h, self.heights[-1:, ::step_c]])
            h = np.column_stack([h, self.heights[::step_r, -1:]])
        rows, cols = h.shape
        x = np.linspace(0.0, self.config.length_mm, cols, dtype=np.float32)
        y = np.linspace(0.0, self.config.width_mm, rows, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        base = float(self.config.base_thickness_mm)
        relief = float(self.config.relief_height_mm)
        zz = base + np.clip(h, 0.0, 1.0) * relief
        zscale = float(self.exaggeration.currentData())
        z_display = base + (zz - base) * zscale

        palettes = {
            "marble": ("#d9d5ca", "#8e999f", "#343b43"),
            "granite": ("#777d82", "#505a63", "#252c33"),
            "light": ("#e5e9ec", "#a9b5bd", "#424d56"),
        }
        top_color, wall_color, floor_color = palettes[self.material.currentData()]
        # A continuous structured surface; no projected re-triangulation.
        ax.plot_surface(
            xx, yy, z_display, color=top_color, rstride=1, cstride=1,
            linewidth=0, antialiased=True, shade=True, alpha=1.0
        )
        # Four boundary walls and a flat back plane, all at the configured base.
        walls = [
            [(x[0], y[0], z_display[0,0]), (x[-1], y[0], z_display[0,-1]),
             (x[-1], y[0], 0), (x[0], y[0], 0)],
            [(x[0], y[-1], z_display[-1,0]), (x[-1], y[-1], z_display[-1,-1]),
             (x[-1], y[-1], 0), (x[0], y[-1], 0)],
            [(x[0], y[0], z_display[0,0]), (x[0], y[-1], z_display[-1,0]),
             (x[0], y[-1], 0), (x[0], y[0], 0)],
            [(x[-1], y[0], z_display[0,-1]), (x[-1], y[-1], z_display[-1,-1]),
             (x[-1], y[-1], 0), (x[-1], y[0], 0)],
        ]
        ax.add_collection3d(Poly3DCollection(
            walls, facecolors=wall_color, edgecolors="#202830",
            linewidths=0.25, alpha=1.0
        ))
        bottom = [[(0,0,0), (self.config.length_mm,0,0),
                   (self.config.length_mm,self.config.width_mm,0),
                   (0,self.config.width_mm,0)]]
        ax.add_collection3d(Poly3DCollection(
            bottom, facecolors=floor_color, edgecolors="#202830", linewidths=0.25
        ))

        ax.set_xlim(0, self.config.length_mm)
        ax.set_ylim(0, self.config.width_mm)
        ax.set_zlim(0, base + relief * zscale)
        ax.set_box_aspect((self.config.length_mm, self.config.width_mm,
                           max(1.0, (base + relief) * zscale)))
        ax.view_init(elev=27, azim=-55)
        ax.set_xlabel("طول (mm)", color="#dce5ed", labelpad=10)
        ax.set_ylabel("عرض (mm)", color="#dce5ed", labelpad=10)
        ax.set_zlabel("ارتفاع (mm)", color="#dce5ed", labelpad=8)
        ax.tick_params(colors="#b9c5cf", labelsize=8)
        ax.set_title("مدل ارتفاعی 2.5D | نمایش با مقیاس قابل تنظیم",
                     color="#f1f5f9", pad=18)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.12, 0.16, 0.20, 1.0))
            axis.pane.set_edgecolor("#46525d")
        ax.grid(True, color="#46525d", alpha=0.25)
        self.figure.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.92)
        self.canvas3d.draw_idle()


class AIObject3DDialog(QDialog):
    """Interactive preview for a genuine TripoSR triangle mesh."""
    def __init__(self, result, parent=None):
        super().__init__(parent)
        self.result = result
        self.mesh = result.mesh
        self.setWindowTitle("GOD'S EYE | مدل سه‌بعدی هوش مصنوعی")
        self.resize(1100, 780)
        self.setStyleSheet("QDialog{background:#151b22;color:#e8edf2;} QLabel{color:#dce5ed;}")
        root = QVBoxLayout(self)
        heading = QLabel(
            f"{getattr(result, 'source_label', 'TRIPOSR 3D OBJECT')}  |  {result.vertex_count:,} رأس  |  "
            f"{result.face_count:,} وجه  |  بسته: {'بله' if result.watertight else 'خیر'}"
        )
        heading.setStyleSheet("font-size:13pt;font-weight:600;padding:8px;color:#f1f5f9;")
        root.addWidget(heading)
        self.figure = Figure(figsize=(10, 7), dpi=90, facecolor="#151b22")
        self.view = FigureCanvasQTAgg(self.figure)
        self.view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(NavigationToolbar2QT(self.view, self))
        root.addWidget(self.view, 1)
        notes = QLabel("\n".join("• " + item for item in result.warnings))
        notes.setWordWrap(True)
        notes.setStyleSheet("color:#e2c58a;padding:8px;")
        root.addWidget(notes)
        actions = QHBoxLayout()
        self.transfer_requested = False
        transfer = QPushButton("استفاده از این مدل در RELIEF CNC")
        transfer.setStyleSheet("background:#176b52;border:1px solid #3bb58c;font-weight:600;")
        transfer.clicked.connect(self._accept_for_relief)
        save = QPushButton("فقط ذخیره مدل سه‌بعدی")
        save.clicked.connect(self.accept)
        close = QPushButton("بستن بدون انتقال")
        close.clicked.connect(self.reject)
        actions.addWidget(transfer)
        actions.addWidget(save)
        actions.addWidget(close)
        root.addLayout(actions)
        self._draw()

    def _accept_for_relief(self):
        self.transfer_requested = True
        self.accept()

    def _draw(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111, projection="3d")
        ax.set_facecolor("#151b22")
        vertices = np.asarray(self.mesh.vertices)
        faces = np.asarray(self.mesh.faces)
        if len(faces) > 18000:
            stride = int(np.ceil(len(faces) / 18000))
            faces = faces[::stride]
        triangles = vertices[faces]
        visual = self.mesh.visual
        if hasattr(visual, "vertex_colors") and len(visual.vertex_colors) == len(vertices):
            vc = np.asarray(visual.vertex_colors, dtype=np.float32) / 255.0
            colors = np.mean(vc[faces], axis=1)
        else:
            colors = (0.72, 0.75, 0.78, 1.0)
        collection = Poly3DCollection(
            triangles, facecolors=colors, edgecolors="none",
            linewidths=0.0, antialiased=True
        )
        ax.add_collection3d(collection)
        low, high = self.mesh.bounds
        center = (low + high) / 2
        extent = np.maximum(high - low, 1e-3)
        radius = float(np.max(extent)) / 2
        ax.set_xlim(center[0]-radius, center[0]+radius)
        ax.set_ylim(center[1]-radius, center[1]+radius)
        ax.set_zlim(low[2], max(high[2], low[2]+1e-3))
        ax.set_box_aspect(extent)
        ax.view_init(elev=25, azim=-55)
        ax.set_xlabel("X (mm)", color="#dce5ed")
        ax.set_ylabel("Y (mm)", color="#dce5ed")
        ax.set_zlabel("Z (mm)", color="#dce5ed")
        ax.tick_params(colors="#b9c5cf", labelsize=8)
        ax.set_title(f"مش سه‌بعدی واقعی | {getattr(self.result, 'source_label', 'TripoSR')}", color="#f1f5f9", pad=14)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.12, 0.16, 0.20, 1.0))
            axis.pane.set_edgecolor("#46525d")
        ax.grid(True, color="#46525d", alpha=0.2)
        self.figure.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.92)
        self.view.draw_idle()


class MeshyCloudWorker(QThread):
    progress = Signal(str, int)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, image_rgb, api_key, target_size_mm, parent=None):
        super().__init__(parent)
        self.image_rgb = np.asarray(image_rgb, dtype=np.uint8).copy()
        self.api_key = str(api_key)
        self.target_size_mm = float(target_size_mm)

    def run(self):
        try:
            from engines.ai.meshy_cloud_engine import MeshyCloudEngine
            engine = MeshyCloudEngine(self.api_key)
            result = engine.reconstruct(
                self.image_rgb,
                target_size_mm=self.target_size_mm,
                progress=lambda stage, fraction: self.progress.emit(
                    str(stage), max(0, min(100, int(float(fraction) * 100)))
                ),
            )
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} | V{VERSION}")
        self.resize(1250, 820)
        self.heightmap = None
        self.mask = None
        self.source_path = None
        self.source_rgb = None
        self.depth_source = 'brightness'
        self.undo_stack = []
        self.redo_stack = []
        self.preview_rect = None
        self.shared_project = SharedProjectState("untitled", 1800, 200, 20, 8)
        self.engine_coordinator = EngineCoordinator(self.shared_project)
        self.cloud_worker = None
        self.cloud_progress = None
        self._build_ui()

    def _build_ui(self):
        self.setStyleSheet("""
            QMainWindow,QWidget { background:#17232e; color:#e7edf3; font-size:10pt; }
            QGroupBox { border:1px solid #31516b; margin-top:10px; padding:8px; font-weight:bold; }
            QGroupBox::title { color:#65b9f5; subcontrol-origin:margin; left:10px; }
            QPushButton { background:#24435b; border:1px solid #4d86ad; padding:8px; border-radius:5px; }
            QPushButton:hover { background:#315f80; }
            QDoubleSpinBox,QSpinBox,QComboBox { background:#0f1922; padding:5px; border:1px solid #42627a; }
        """)
        root = QWidget(); self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        left = QVBoxLayout(); layout.addLayout(left, 1)
        self.canvas = ReliefCanvas(self); layout.addWidget(self.canvas, 4)

        files = QGroupBox("پروژه و فایل"); fl = QVBoxLayout(files)
        self._button(fl, "باز کردن تصویر", self.open_image)
        self._button(fl, "باز کردن پروژه GEYE", self.load_project)
        self._button(fl, "ذخیره پروژه GEYE", self.save_project)
        workflows = QGroupBox("مسیرهای مستقل ساخت")
        wf = QVBoxLayout(workflows)
        self._button(wf, "AI 3D محلی | TripoSR روی کامپیوتر", self.generate_ai_3d_object)
        self._button(wf, "AI 3D ابری | Meshy 7.5 (نیازمند API و اعتبار)", self.generate_cloud_ai_3d_object)
        self._button(wf, "ورود مدل سه‌بعدی از سایت‌ها | GLB / OBJ / PLY / STL", self.import_external_3d_mesh)
        self._button(wf, "RELIEF CNC | کارگاه نقش‌برجسته سنگی", self.open_relief_cnc)
        left.addWidget(workflows)

        self._button(fl, "تخمین عمق هوشمند آفلاین از عکس", self.estimate_photo_depth)
        self._button(fl, "نمای سه‌بعدی تعاملی", self.show_3d_preview)
        self._button(fl, "گزارش آماده‌سازی CNC", self.show_cnc_diagnostics)
        self._button(fl, "خروجی STL", self.export_stl)
        left.addWidget(files)

        dims = QGroupBox("ابعاد قطعه کار (میلی‌متر)"); form = QFormLayout(dims)
        self.length = self._double(1800, 1, 10000, 1)
        self.width = self._double(200, 1, 5000, 1)
        self.relief = self._double(20, 0.1, 500, 0.5)
        self.base = self._double(8, 0.5, 500, 0.5)
        self.resolution = self._spin(240, 32, 512)
        form.addRow("طول", self.length); form.addRow("عرض", self.width)
        form.addRow("ارتفاع برجستگی", self.relief); form.addRow("ضخامت پشت", self.base)
        form.addRow("رزولوشن طولی", self.resolution)
        left.addWidget(dims)

        sculpt = QGroupBox("ویرایش موضعی"); sf = QFormLayout(sculpt)
        self.tool = QComboBox(); self.tool.addItems(["افزایش ارتفاع", "کاهش ارتفاع", "نرم‌سازی", "ماسک محافظ", "پاک کردن ماسک"])
        self.brush = self._spin(30, 2, 300)
        self.strength = self._spin(25, 1, 100)
        sf.addRow("ابزار", self.tool); sf.addRow("اندازه قلم", self.brush); sf.addRow("قدرت", self.strength)
        left.addWidget(sculpt)

        depth = QGroupBox("تنظیمات تبدیل تصویر به عمق")
        df = QFormLayout(depth)
        self.depth_gamma = self._double(1.35, 0.25, 3.0, 0.05)
        self.depth_detail = self._double(0.25, 0.0, 1.0, 0.05)
        self.depth_smoothing = self._double(0.6, 0.0, 3.0, 0.1)
        self.depth_invert = QComboBox()
        self.depth_invert.addItems(["روشن‌تر = برجسته‌تر", "تیره‌تر = برجسته‌تر"])
        df.addRow("گامای عمق", self.depth_gamma)
        df.addRow("حفظ جزئیات", self.depth_detail)
        df.addRow("کاهش نویز", self.depth_smoothing)
        df.addRow("جهت عمق", self.depth_invert)
        left.addWidget(depth)

        self._button(left, "Undo", self.undo)
        self._button(left, "Redo", self.redo)
        self._button(left, "تبدیل مجدد از روشنایی تصویر", self.rebuild_height)
        left.addStretch(1)
        self.statusBar().showMessage("آماده | مدل ارتفاعی 2.5D")

    def _button(self, parent, text, callback):
        b = QPushButton(text); b.clicked.connect(callback); parent.addWidget(b); return b

    def _double(self, value, low, high, step):
        w = QDoubleSpinBox(); w.setRange(low, high); w.setValue(value); w.setSingleStep(step); w.setDecimals(2); return w

    def _spin(self, value, low, high):
        w = QSpinBox(); w.setRange(low, high); w.setValue(value); return w

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "انتخاب تصویر", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path: return
        try:
            rgb_image = Image.open(path).convert("RGB")
            rgb_image.thumbnail((900, 900), Image.Resampling.LANCZOS)
            self.source_rgb = np.asarray(rgb_image, dtype=np.uint8).copy()
            self.engine_coordinator.set_source_image(self.source_rgb)
            arr = np.asarray(rgb_image.convert("L"), dtype=np.float32) / 255.0
            self.source_path = path
            self.depth_source = 'brightness'
            self.heightmap = arr
            self.mask = np.zeros(arr.shape, dtype=np.float32)
            self.undo_stack.clear(); self.redo_stack.clear()
            self.render_preview()
            self.statusBar().showMessage(
                f"تصویر بارگذاری شد: {Path(path).name} | در حال نمایش برجستگی سه‌بعدی اولیه..."
            )
            # Open the actual rotatable 3D surface immediately, instead of leaving
            # the user with only the flat 2D source-image canvas.
            QApplication.processEvents()
            self.show_3d_preview()
            self.statusBar().showMessage(
                "نمای سه‌بعدی آماده است | برای عمق هوشمندتر، ابتدا «تخمین عمق هوشمند آفلاین» را اجرا کنید."
            )
        except Exception as e:
            QMessageBox.critical(self, "خطا", str(e))


    def open_relief_cnc(self):
        if self.heightmap is None and self.shared_project.ai_mesh is None:
            QMessageBox.warning(self, "توجه", "برای شروع مسیر RELIEF CNC ابتدا تصویر را باز کنید یا پروژه GEYE را بارگذاری کنید.")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("GOD'S EYE | کارگاه مستقل RELIEF CNC")
        dialog.resize(620, 420)
        dialog.setStyleSheet("QDialog{background:#17232e;color:#e7edf3;} QLabel{color:#e7edf3;} QPushButton{background:#24435b;border:1px solid #4d86ad;padding:10px;border-radius:5px;}")
        layout = QVBoxLayout(dialog)
        title = QLabel("RELIEF CNC WORKSPACE")
        title.setStyleSheet("font-size:16pt;font-weight:700;color:#65b9f5;padding:8px;")
        layout.addWidget(title)
        description = QLabel(
            "مسیر اختصاصی نقش‌برجسته سنگی با پشت صاف. ابعاد، ارتفاع برجستگی، ضخامت پشت، "
            "رزولوشن و ابزارهای ویرایش از تنظیمات اصلی قابل کنترل هستند. "
            "اگر مش TripoSR وارد شده باشد، هندسه سه‌بعدی به نقش‌برجسته با پشت صاف تبدیل می‌شود؛ در غیر این صورت از نقشه ارتفاعی استفاده می‌شود. این نسخه هنوز CAM کامل یا تولید G-code نیست."
        )
        description.setWordWrap(True)
        layout.addWidget(description)
        layout.addWidget(QLabel(
            f"ابعاد فعلی: {self.length.value():g} × {self.width.value():g} mm"
            f"   |   برجستگی: {self.relief.value():g} mm"
            f"   |   ضخامت پشت: {self.base.value():g} mm"
        ))
        self._button(layout, "۱) پیش‌نمایش سه‌بعدی نقش‌برجسته", self.show_3d_preview)
        self._button(layout, "۲) تحلیل اولیه سطح برای CNC", self.show_cnc_diagnostics)
        self._button(layout, "۳) اعتبارسنجی هندسه و ذخیره STL", self.export_stl)
        close = QPushButton("بستن کارگاه")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec()

    def generate_ai_3d_object(self):
        if not self.source_path and self.source_rgb is None:
            QMessageBox.warning(self, "توجه", "ابتدا یک تصویر باز کنید.")
            return
        model_dir = Path(__file__).resolve().parent / "models" / "triposr"
        engine = TripoSRONNXEngine(model_dir, threads=2)
        missing = engine.missing_models()
        if missing:
            QMessageBox.information(
                self, "موتور سه‌بعدی هنوز دریافت نشده",
                "برای نصب یک‌بارهٔ مدل‌های آفلاین، PowerShell را در پوشه پروژه باز کنید و این دستورها را جداگانه اجرا کنید:\n\n"
                "py -3.11 -m pip install -r requirements-ai.txt\n"
                "py -3.11 scripts\\download_triposr_models.py\n\n"
                "حجم دانلود حدود 610 مگابایت است. پس از دریافت، تولید مدل بدون اینترنت انجام می‌شود."
            )
            return
        source = self.source_path if self.source_path and Path(self.source_path).is_file() else self.source_rgb
        progress = QProgressDialog("آماده‌سازی موتور TripoSR...", None, 0, 100, self)
        progress.setWindowTitle("تولید مدل سه‌بعدی")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.show()
        QApplication.processEvents()
        try:
            def report(stage, fraction):
                progress.setLabelText(stage)
                progress.setValue(max(0, min(100, int(fraction * 100))))
                QApplication.processEvents()

            result = engine.reconstruct(
                source, resolution=48,
                target_size_mm=float(self.width.value()),
                progress=report
            )
            progress.close()
            preview = AIObject3DDialog(result, self)
            if preview.exec() != QDialog.Accepted:
                return
            if preview.transfer_requested:
                self.engine_coordinator.set_ai_mesh(result.mesh)
                self.statusBar().showMessage(
                    f"مش TripoSR وارد پروژه شد: {result.vertex_count:,} رأس و {result.face_count:,} وجه؛ در حال ساخت نقش‌برجسته CNC..."
                )
                QApplication.processEvents()
                self.show_3d_preview()
            filters = "GLB Mesh (*.glb);;Wavefront OBJ (*.obj);;STL Mesh (*.stl);;PLY Mesh (*.ply)"
            path, selected = QFileDialog.getSaveFileName(self, "ذخیره مدل سه‌بعدی", "", filters)
            if not path:
                return
            suffix = Path(path).suffix.lower()
            if not suffix:
                suffix = ".glb" if "GLB" in selected else ".obj" if "OBJ" in selected else ".stl" if "STL" in selected else ".ply"
                path += suffix
            if suffix == ".stl" and not result.mesh.is_watertight:
                QMessageBox.warning(
                    self, "STL غیرقابل تأیید",
                    "این مش بسته نیست؛ خروجی STL برای ماشین‌کاری مسدود شد. ابتدا مش را تعمیر کنید."
                )
                return
            result.mesh.export(path)
            QMessageBox.information(
                self, "مدل ذخیره شد",
                f"مدل سه‌بعدی ذخیره شد:\n{path}\n\n"
                f"رأس‌ها: {result.vertex_count:,}\nوجه‌ها: {result.face_count:,}\n"
                f"بسته: {'بله' if result.watertight else 'خیر'}\n\n"
                "این مدل از یک عکس بازسازی شده و پشت آن تخمینی است؛ برای CNC باید جداگانه بررسی شود."
            )
            self.statusBar().showMessage("مدل سه‌بعدی TripoSR ساخته و ذخیره شد.")
        except TripoSRUnavailable as exc:
            progress.close()
            QMessageBox.warning(self, "موتور AI در دسترس نیست", str(exc))
        except Exception as exc:
            progress.close()
            QMessageBox.critical(self, "خطای بازسازی سه‌بعدی", str(exc))
        finally:
            engine.release()

    def import_external_3d_mesh(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "وارد کردن مدل ساخته‌شده در سایت دیگر", "",
            "3D Mesh (*.glb *.gltf *.obj *.ply *.stl)"
        )
        if not path:
            return
        try:
            loaded = trimesh.load(path, force="scene", process=True)
            if isinstance(loaded, trimesh.Trimesh):
                mesh = loaded
            elif isinstance(loaded, trimesh.Scene):
                parts = []
                for node in loaded.graph.nodes_geometry:
                    transform, geometry_name = loaded.graph.get(node)
                    geometry = loaded.geometry.get(geometry_name)
                    if isinstance(geometry, trimesh.Trimesh) and len(geometry.faces):
                        part = geometry.copy()
                        part.apply_transform(transform)
                        parts.append(part)
                if not parts:
                    raise ValueError("فایل انتخاب‌شده مش سه‌بعدی قابل استفاده ندارد.")
                mesh = trimesh.util.concatenate(parts)
            else:
                raise ValueError("ساختار فایل سه‌بعدی پشتیبانی نمی‌شود.")

            if len(mesh.vertices) < 4 or len(mesh.faces) < 4:
                raise ValueError("مدل واردشده رأس یا وجه کافی ندارد.")
            if not np.isfinite(mesh.vertices).all():
                raise ValueError("مدل واردشده مختصات نامعتبر دارد.")
            bounds = mesh.bounds
            extent = bounds[1] - bounds[0]
            longest = float(np.max(extent))
            if not np.isfinite(longest) or longest <= 1e-8:
                raise ValueError("ابعاد مدل واردشده صفر یا نامعتبر است.")
            mesh.apply_scale(float(self.width.value()) / longest)
            bounds = mesh.bounds
            mesh.apply_translation([
                -float((bounds[0, 0] + bounds[1, 0]) / 2.0),
                -float((bounds[0, 1] + bounds[1, 1]) / 2.0),
                -float(bounds[0, 2]),
            ])
            self.engine_coordinator.set_ai_mesh(mesh)
            self.statusBar().showMessage(
                f"مدل وارد شد: {len(mesh.vertices):,} رأس، {len(mesh.faces):,} وجه"
            )
            QMessageBox.information(
                self, "مدل سه‌بعدی وارد شد",
                f"فایل: {Path(path).name}\n"
                f"رأس‌ها: {len(mesh.vertices):,}\n"
                f"وجه‌ها: {len(mesh.faces):,}\n"
                f"مش بسته: {'بله' if mesh.is_watertight else 'خیر'}\n\n"
                "برای انتقال به نقش‌برجسته، پنجره پیش‌نمایش RELIEF را باز کنید. "
                "مدل غیر بسته برای CNC باید جداگانه تعمیر و بررسی شود."
            )
            self.show_3d_preview()
        except Exception as exc:
            QMessageBox.critical(self, "ورود مدل ناموفق بود", str(exc))

    def generate_cloud_ai_3d_object(self):
        if self.source_rgb is None:
            QMessageBox.warning(self, "تصویر موجود نیست", "ابتدا تصویر را باز کنید.")
            return
        if self.cloud_worker is not None and self.cloud_worker.isRunning():
            QMessageBox.information(self, "در حال اجرا", "یک درخواست AI ابری هنوز در حال انجام است.")
            return

        api_key = os.environ.get("MESHY_API_KEY", "").strip()
        if not api_key:
            api_key, accepted = QInputDialog.getText(
                self, "کلید Meshy API",
                "کلید API سرویس Meshy را وارد کنید. کلید فقط تا پایان این اجرا در حافظه می‌ماند:",
                QLineEdit.Password
            )
            if not accepted or not api_key.strip():
                return
            api_key = api_key.strip()

        consent = QMessageBox.warning(
            self, "ارسال تصویر به هوش مصنوعی ابری",
            "برای ساخت مدل، تصویر فعلی به سرور Meshy ارسال می‌شود.\n"
            "این مسیر آفلاین نیست و از اعتبار حساب Meshy مصرف می‌کند؛ هزینه دقیق را در حساب/API بررسی کنید.\n"
            "کلید API در برنامه یا پروژه ذخیره نمی‌شود.\n\n"
            "آیا ارسال تصویر و شروع ساخت ابری را تأیید می‌کنید؟",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if consent != QMessageBox.Yes:
            return

        self.cloud_progress = QProgressDialog("در حال اتصال به Meshy Cloud...", None, 0, 100, self)
        self.cloud_progress.setWindowTitle("AI 3D ابری")
        self.cloud_progress.setWindowModality(Qt.WindowModal)
        self.cloud_progress.setMinimumDuration(0)
        self.cloud_progress.setAutoClose(False)
        self.cloud_progress.setAutoReset(False)
        self.cloud_progress.show()
        self.cloud_worker = MeshyCloudWorker(
            self.source_rgb, api_key, float(self.width.value()), self
        )
        self.cloud_worker.progress.connect(self._on_cloud_ai_progress)
        self.cloud_worker.succeeded.connect(self._on_cloud_ai_succeeded)
        self.cloud_worker.failed.connect(self._on_cloud_ai_failed)
        self.cloud_worker.finished.connect(self._on_cloud_worker_finished)
        self.cloud_worker.start()

    def _on_cloud_worker_finished(self):
        worker = self.cloud_worker
        self.cloud_worker = None
        if worker is not None:
            worker.deleteLater()

    def _on_cloud_ai_progress(self, stage, percent):
        if self.cloud_progress is not None:
            self.cloud_progress.setLabelText(str(stage))
            self.cloud_progress.setValue(int(percent))

    def _on_cloud_ai_failed(self, message):
        if self.cloud_progress is not None:
            self.cloud_progress.close()
            self.cloud_progress = None
        self.statusBar().showMessage("ساخت مدل ابری ناموفق شد.")
        QMessageBox.critical(self, "خطای AI ابری", str(message))

    def _on_cloud_ai_succeeded(self, result):
        if self.cloud_progress is not None:
            self.cloud_progress.close()
            self.cloud_progress = None
        self.statusBar().showMessage(
            f"مدل Meshy دریافت شد: {result.vertex_count:,} رأس و {result.face_count:,} وجه"
        )
        preview = AIObject3DDialog(result, self)
        if preview.exec() != QDialog.Accepted:
            return
        if preview.transfer_requested:
            try:
                self.engine_coordinator.set_ai_mesh(result.mesh)
                self.statusBar().showMessage(
                    "مدل ابری وارد پروژه شد؛ در حال تبدیل مش به نقش‌برجسته RELIEF CNC..."
                )
                QApplication.processEvents()
                self.show_3d_preview()
            except Exception as exc:
                QMessageBox.critical(self, "انتقال به RELIEF ناموفق بود", str(exc))
                return

        filters = "GLB Mesh (*.glb);;Wavefront OBJ (*.obj);;STL Mesh (*.stl);;PLY Mesh (*.ply)"
        path, selected = QFileDialog.getSaveFileName(self, "ذخیره مدل AI ابری", "", filters)
        if not path:
            return
        suffix = Path(path).suffix.lower()
        if not suffix:
            suffix = ".glb" if "GLB" in selected else ".obj" if "OBJ" in selected else ".stl" if "STL" in selected else ".ply"
            path += suffix
        if suffix == ".stl" and not result.mesh.is_watertight:
            QMessageBox.warning(
                self, "STL غیرقابل تأیید",
                "مش ابری بسته نیست؛ خروجی STL برای ماشین‌کاری مسدود شد."
            )
            return
        try:
            result.mesh.export(path)
            QMessageBox.information(
                self, "مدل ابری ذخیره شد",
                f"مدل ذخیره شد:\n{path}\n\n"
                f"رأس‌ها: {result.vertex_count:,}\nوجه‌ها: {result.face_count:,}\n"
                f"بسته: {'بله' if result.watertight else 'خیر'}\n"
                f"شناسه کار Meshy: {result.task_id}\n\n"
                "بازسازی تک‌عکس تخمینی است؛ برای CNC اعتبارسنجی مستقل الزامی است."
            )
        except Exception as exc:
            QMessageBox.critical(self, "ذخیره مدل ناموفق بود", str(exc))

    def estimate_photo_depth(self):
        if self.source_rgb is None:
            QMessageBox.warning(self, "توجه", "ابتدا یک عکس جدید باز کنید. پروژه‌های قدیمی تصویر رنگی اصلی را نگه نمی‌دارند.")
            return
        model_path = Path(__file__).resolve().parent / "models" / "midas_small.onnx"
        try:
            self.statusBar().showMessage("تخمین عمق آفلاین با حفظ تناسب تصویر و اصلاح لبه‌ها روی CPU...")
            QApplication.processEvents()
            estimator = MidasSmallOnnxEstimator(model_path)
            depth = estimator.estimate(self.source_rgb)
            self.engine_coordinator.propose_ai_height(depth)
            answer = QMessageBox.question(
                self, "پیشنهاد هوش مصنوعی آماده است",
                "نقشه عمق نسبی ساخته شد. آیا می‌خواهید این پیشنهاد جایگزین نقشه عمق فعلی شود؟\n\n"
                "این عمق اندازه‌گیری واقعی نیست. اگر در این فاصله داده پروژه تغییر کرده باشد، "
                "پیشنهاد قدیمی قابل اعمال نخواهد بود.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if answer != QMessageBox.Yes:
                self.engine_coordinator.discard_ai_proposal()
                self.statusBar().showMessage("پیشنهاد AI رد شد؛ داده‌های مجسمه‌سازی بدون تغییر ماند.")
                return
            self._snapshot()
            self.engine_coordinator.apply_ai_proposal()
            self.heightmap = depth.copy()
            self.depth_source = 'midas-small-onnx'
            self.render_preview()
            self.statusBar().showMessage("پیشنهاد عمق AI با اصلاح لبه‌ها اعمال شد؛ عمق نسبی است و جداسازی معنایی/بازسازی حجم واقعی نیست.")
        except DepthModelUnavailable as e:
            self.statusBar().showMessage("مدل عمق آفلاین در دسترس نیست.")
            QMessageBox.warning(self, "مدل هوش مصنوعی نصب نیست", str(e))
        except Exception as e:
            self.statusBar().showMessage("تخمین عمق ناموفق بود.")
            QMessageBox.critical(self, "خطای تخمین عمق", str(e))

    def rebuild_height(self):
        if self.heightmap is None: return
        self._snapshot()
        if self.source_path and os.path.exists(self.source_path):
            im = Image.open(self.source_path).convert("L")
            im.thumbnail((900,900), Image.Resampling.LANCZOS)
            self.heightmap = np.asarray(im, dtype=np.float32)/255.0
            self.source_rgb = np.asarray(Image.open(self.source_path).convert("RGB").resize(im.size), dtype=np.uint8).copy()
            self.depth_source = 'brightness'
            self.mask = np.zeros(self.heightmap.shape, dtype=np.float32)
        self.render_preview()

    def _snapshot(self):
        if self.heightmap is not None:
            self.undo_stack.append((self.heightmap.copy(), self.mask.copy()))
            if len(self.undo_stack) > 15: self.undo_stack.pop(0)
            self.redo_stack.clear()

    def undo(self):
        if not self.undo_stack: return
        self.redo_stack.append((self.heightmap.copy(), self.mask.copy()))
        self.heightmap, self.mask = self.undo_stack.pop()
        self.render_preview()

    def redo(self):
        if not self.redo_stack: return
        self.undo_stack.append((self.heightmap.copy(), self.mask.copy()))
        self.heightmap, self.mask = self.redo_stack.pop()
        self.render_preview()

    def paint_at(self, x, y):
        if self.heightmap is None: return
        pix = self.canvas.pixmap()
        if pix is None or pix.isNull(): return
        label_w, label_h = self.canvas.width(), self.canvas.height()
        pm_w, pm_h = pix.width(), pix.height()
        ox, oy = (label_w-pm_w)/2, (label_h-pm_h)/2
        if x < ox or y < oy or x >= ox+pm_w or y >= oy+pm_h: return
        h, w = self.heightmap.shape
        cx = int((x-ox)/pm_w*w); cy = int((y-oy)/pm_h*h)
        radius = max(1, int(self.brush.value() * min(h,w) / 500))
        y0,y1=max(0,cy-radius),min(h,cy+radius+1)
        x0,x1=max(0,cx-radius),min(w,cx+radius+1)
        yy,xx=np.ogrid[y0:y1,x0:x1]
        dist=np.sqrt((xx-cx)**2+(yy-cy)**2)
        fall=np.clip(1-dist/radius,0,1)
        amount=(self.strength.value()/100.0)*0.08*fall
        mode=self.tool.currentIndex()
        if mode == 3:
            self.mask[y0:y1,x0:x1]=np.maximum(self.mask[y0:y1,x0:x1],fall)
        elif mode == 4:
            self.mask[y0:y1,x0:x1]=np.maximum(0,self.mask[y0:y1,x0:x1]-fall)
        else:
            editable=(self.mask[y0:y1,x0:x1] < 0.5).astype(np.float32)
            if mode == 0: self.heightmap[y0:y1,x0:x1] += amount*editable
            elif mode == 1: self.heightmap[y0:y1,x0:x1] -= amount*editable
            elif mode == 2:
                region=self.heightmap[y0:y1,x0:x1]
                blur=np.asarray(Image.fromarray(np.uint8(np.clip(self.heightmap,0,1)*255)).filter(ImageFilter.GaussianBlur(2)),dtype=np.float32)/255
                blend=0.35*fall*editable
                self.heightmap[y0:y1,x0:x1] = region*(1-blend)+blur[y0:y1,x0:x1]*blend
        self.heightmap=np.clip(self.heightmap,0,1)
        self.render_preview()

    def _sync_engine_state(self, origin="ui"):
        if self.heightmap is None:
            return
        self.shared_project.length_mm = float(self.length.value())
        self.shared_project.width_mm = float(self.width.value())
        self.shared_project.relief_height_mm = float(self.relief.value())
        self.shared_project.base_thickness_mm = float(self.base.value())
        self.shared_project.mask = None if self.mask is None else self.mask.copy()
        if self.source_rgb is not None:
            self.shared_project.source_rgb = self.source_rgb.copy()
        self.engine_coordinator.update_height_field(self.heightmap, origin=origin)

    def engine_health_report(self):
        return self.engine_coordinator.health_report()

    def render_preview(self):
        if self.heightmap is None: return
        self._sync_engine_state(origin="editor")
        shaped = enhance_height_field(
            self.heightmap, self.depth_gamma.value(), self.depth_detail.value(),
            self.depth_smoothing.value(), self.depth_invert.currentIndex() == 1
        )
        a=np.clip(shaped*255,0,255).astype(np.uint8)
        # Simple shaded height-map preview; not a rotatable 3D viewport.
        gy,gx=np.gradient(a.astype(np.float32))
        shade=np.clip(150 - gx*0.7 - gy*0.7, 45, 230)
        rgb=np.stack([np.clip(a*0.72+shade*0.28,0,255), np.clip(a*0.72+shade*0.28,0,255), np.clip(a*0.72+shade*0.28+12,0,255)],axis=2).astype(np.uint8)
        rgb[self.mask>0.1]=[70,150,210]
        h,w=rgb.shape[:2]
        q=QImage(rgb.data,w,h,3*w,QImage.Format_RGB888).copy()
        pm=QPixmap.fromImage(q).scaled(self.canvas.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation)
        self.canvas.setPixmap(pm)

    def save_project(self):
        if self.heightmap is None: return
        path,_=QFileDialog.getSaveFileName(self,"ذخیره پروژه","","GOD'S EYE Project (*.geye)")
        if not path: return
        if not path.lower().endswith(".geye"): path += ".geye"
        meta={"version":VERSION,"length":self.length.value(),"width":self.width.value(),"relief":self.relief.value(),"base":self.base.value(),"resolution":self.resolution.value(),"has_ai_mesh":self.shared_project.ai_mesh is not None}
        try:
            with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED) as z:
                z.writestr("settings.json",json.dumps(meta,ensure_ascii=False))
                b=io.BytesIO(); np.save(b,self.heightmap); z.writestr("heightmap.npy",b.getvalue())
                b=io.BytesIO(); np.save(b,self.mask); z.writestr("mask.npy",b.getvalue())
                if self.shared_project.ai_mesh is not None:
                    b=io.BytesIO(); np.save(b,np.asarray(self.shared_project.ai_mesh.vertices,dtype=np.float32)); z.writestr("ai_mesh_vertices.npy",b.getvalue())
                    b=io.BytesIO(); np.save(b,np.asarray(self.shared_project.ai_mesh.faces,dtype=np.int32)); z.writestr("ai_mesh_faces.npy",b.getvalue())
            self.statusBar().showMessage("پروژه ذخیره شد")
        except Exception as e: QMessageBox.critical(self,"خطا",str(e))

    def load_project(self):
        path,_=QFileDialog.getOpenFileName(self,"باز کردن پروژه","","GOD'S EYE Project (*.geye)")
        if not path: return
        try:
            with zipfile.ZipFile(path,"r") as z:
                names=set(z.namelist())
                meta=json.loads(z.read("settings.json"))
                self.heightmap=np.load(io.BytesIO(z.read("heightmap.npy")))
                self.mask=np.load(io.BytesIO(z.read("mask.npy")))
                ai_vertices=np.load(io.BytesIO(z.read("ai_mesh_vertices.npy"))) if "ai_mesh_vertices.npy" in names else None
                ai_faces=np.load(io.BytesIO(z.read("ai_mesh_faces.npy"))) if "ai_mesh_faces.npy" in names else None
            self.length.setValue(meta.get("length",1800)); self.width.setValue(meta.get("width",200))
            self.relief.setValue(meta.get("relief",20)); self.base.setValue(meta.get("base",8))
            self.resolution.setValue(meta.get("resolution",240))
            self.source_path=None; self.source_rgb=None; self.shared_project.source_rgb=None
            self.engine_coordinator.discard_ai_proposal()
            self.depth_source='project-depth'; self.undo_stack.clear(); self.redo_stack.clear()
            self.render_preview()
            if ai_vertices is not None and ai_faces is not None:
                self.engine_coordinator.set_ai_mesh(trimesh.Trimesh(vertices=ai_vertices, faces=ai_faces, process=False))
            self.statusBar().showMessage("پروژه باز شد")
        except Exception as e: QMessageBox.critical(self,"خطا",str(e))

    def show_3d_preview(self):
        if self.heightmap is None and self.shared_project.ai_mesh is None:
            QMessageBox.warning(self, "توجه", "ابتدا یک تصویر یا مش سه‌بعدی وارد کنید.")
            return
        try:
            # Preview is intentionally lower resolution for the older CPU/GPU.
            # STL export continues to use the user's full selected resolution.
            preview_config = GeometryConfig(
                length_mm=float(self.length.value()),
                width_mm=float(self.width.value()),
                relief_height_mm=float(self.relief.value()),
                base_thickness_mm=float(self.base.value()),
                max_resolution=128,
                fit_mode="contain",
            )
            self.shared_project.length_mm = preview_config.length_mm
            self.shared_project.width_mm = preview_config.width_mm
            self.shared_project.relief_height_mm = preview_config.relief_height_mm
            self.shared_project.base_thickness_mm = preview_config.base_thickness_mm
            if self.shared_project.ai_mesh is None:
                shaped = enhance_height_field(
                    self.heightmap, self.depth_gamma.value(), self.depth_detail.value(),
                    self.depth_smoothing.value(), self.depth_invert.currentIndex() == 1
                )
                self.engine_coordinator.update_height_field(shaped, origin="preview_request")
            result = self.engine_coordinator.build_geometry(max_resolution=128, fit_mode="contain")
            if not result.validation.passed:
                QMessageBox.critical(
                    self, "خطای هندسه",
                    "مدل سه‌بعدی ساخته نشد:\\n" + "\\n".join(result.validation.errors)
                )
                return
            self.engine_coordinator.mark_preview_complete()
            if self.shared_project.ai_mesh is not None:
                self.statusBar().showMessage(
                    f"پیش‌نمایش RELIEF از مش AI ساخته شد | دامنه ارتفاع: {float(result.height_field.max()-result.height_field.min()):.3f}"
                )
            dialog = Relief3DDialog(result.height_field, preview_config, self)
            dialog.exec()
        except Exception as e:
            QMessageBox.critical(self, "خطای نمای سه‌بعدی", str(e))

    def show_cnc_diagnostics(self):
        if self.heightmap is None and self.shared_project.ai_mesh is None:
            QMessageBox.warning(self, "توجه", "ابتدا یک تصویر یا مش سه‌بعدی وارد کنید.")
            return
        try:
            if self.shared_project.ai_mesh is not None:
                geometry = self.engine_coordinator.build_geometry(max_resolution=128, fit_mode="contain")
                shaped = geometry.height_field
            else:
                shaped = enhance_height_field(
                    self.heightmap, self.depth_gamma.value(), self.depth_detail.value(),
                    self.depth_smoothing.value(), self.depth_invert.currentIndex() == 1
                )
            report = analyze_surface(
                shaped, float(self.length.value()), float(self.width.value()),
                float(self.relief.value())
            )
            summary = (
                "گزارش سطح برای بررسی اولیه CNC\\n\\n"
                f"گام نمونه‌برداری X: {report.sample_pitch_x_mm:.3f} mm\\n"
                f"گام نمونه‌برداری Y: {report.sample_pitch_y_mm:.3f} mm\\n"
                f"بیشترین شیب سطح: {report.max_slope_deg:.1f} درجه\\n"
                f"صدک ۹۵ شیب: {report.percentile95_slope_deg:.1f} درجه\\n"
                f"بیشترین اختلاف ارتفاع بین نمونه‌های مجاور: {report.max_neighbor_step_mm:.3f} mm\\n"
                f"تعداد نمونه‌ها: {report.sample_count:,}\\n\\n"
                + "\\n".join("• " + note for note in report.notes)
            )
            QMessageBox.information(self, "گزارش آماده‌سازی CNC", summary)
        except Exception as e:
            QMessageBox.critical(self, "خطای تحلیل سطح", str(e))

    def export_stl(self):
        if self.heightmap is None and self.shared_project.ai_mesh is None:
            QMessageBox.warning(self, "توجه", "ابتدا یک تصویر یا مش سه‌بعدی وارد کنید.")
            return

        try:
            config = GeometryConfig(
                length_mm=float(self.length.value()),
                width_mm=float(self.width.value()),
                relief_height_mm=float(self.relief.value()),
                base_thickness_mm=float(self.base.value()),
                max_resolution=int(self.resolution.value()),
                fit_mode="contain",
            )
            self.shared_project.length_mm = config.length_mm
            self.shared_project.width_mm = config.width_mm
            self.shared_project.relief_height_mm = config.relief_height_mm
            self.shared_project.base_thickness_mm = config.base_thickness_mm
            if self.shared_project.ai_mesh is None:
                shaped_height = enhance_height_field(
                    self.heightmap, self.depth_gamma.value(), self.depth_detail.value(),
                    self.depth_smoothing.value(), self.depth_invert.currentIndex() == 1
                )
                self.engine_coordinator.update_height_field(shaped_height, origin="stl_export_request")
            result = self.engine_coordinator.build_geometry(max_resolution=config.max_resolution, fit_mode=config.fit_mode)
            report = result.validation

            if not report.passed:
                details = "\n".join(report.errors)
                QMessageBox.critical(
                    self, "اعتبارسنجی هندسه ناموفق",
                    "خروجی STL ذخیره نشد.\n\n" + details
                )
                return

            warning_text = "\n".join(report.warnings) if report.warnings else "هشداری ثبت نشد."
            summary = (
                f"نتیجه: اعتبارسنجی ساختاری اولیه موفق\n"
                f"تعداد رأس‌ها: {report.vertex_count:,}\n"
                f"تعداد وجه‌ها: {report.face_count:,}\n"
                f"حجم تقریبی: {report.volume_mm3:,.2f} mm³\n"
                f"ابعاد قطعه: {config.length_mm:g} × {config.width_mm:g} mm\n\n"
                "توجه: این بررسی جایگزین کنترل CAM، ابزار و دستگاه نیست.\n\n"
                f"هشدارها:\n{warning_text}\n\n"
                "برای ادامه، ابتدا تأیید کنید."
            )
            answer = QMessageBox.question(
                self, "گزارش اعتبارسنجی هندسه", summary,
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if answer != QMessageBox.Yes:
                return
            self.engine_coordinator.require_export_approval()

            path, _ = QFileDialog.getSaveFileName(
                self, "ذخیره STL", "", "STL Mesh (*.stl)"
            )
            if not path:
                return
            if not path.lower().endswith(".stl"):
                path += ".stl"

            GeometryEngine().export_stl(result, path)
            QMessageBox.information(
                self, "خروجی ذخیره شد",
                f"STL ذخیره شد:\n{path}\n\n"
                "پیش از ماشین‌کاری، آن را در نرم‌افزار CAM بررسی کنید."
            )
            self.statusBar().showMessage("STL با اعتبارسنجی ساختاری ذخیره شد.")
        except Exception as e:
            QMessageBox.critical(self, "خطای خروجی STL", str(e))

def main():
    app=QApplication(sys.argv)
    win=MainWindow(); win.show()
    sys.exit(app.exec())

if __name__=="__main__":
    main()
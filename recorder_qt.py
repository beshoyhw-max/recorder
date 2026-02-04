"""
PySide6 Camera Recorder Application with GPU Acceleration.
Dynamic grid layout supporting 1-8 cameras.
"""

import sys
import cv2
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QPushButton, QGroupBox, QScrollArea,
    QDockWidget, QLineEdit, QFormLayout, QStatusBar, QMessageBox,
    QSizePolicy
)
from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtGui import QImage, QPixmap, QFont, QColor, QPalette

# Import existing backend
from recorder_utils import RecordingManager, get_disk_usage


# Dark theme stylesheet
DARK_STYLE = """
QMainWindow {
    background-color: #1e1e1e;
}
QWidget {
    background-color: #2d2d2d;
    color: #ffffff;
    font-family: 'Segoe UI', Arial, sans-serif;
}
QLabel {
    color: #ffffff;
}
QPushButton {
    background-color: #3d3d3d;
    border: 1px solid #555555;
    border-radius: 4px;
    padding: 8px 16px;
    color: #ffffff;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #4d4d4d;
    border-color: #666666;
}
QPushButton:pressed {
    background-color: #2d2d2d;
}
QPushButton#recButton {
    background-color: #c0392b;
    border-color: #a93226;
}
QPushButton#recButton:hover {
    background-color: #e74c3c;
}
QPushButton#stopButton {
    background-color: #7f8c8d;
}
QPushButton#pauseButton {
    background-color: #f39c12;
    color: #000000;
}
QGroupBox {
    border: 1px solid #555555;
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 10px;
    font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: #00aaff;
}
QLineEdit {
    background-color: #3d3d3d;
    border: 1px solid #555555;
    border-radius: 4px;
    padding: 6px;
    color: #ffffff;
}
QScrollArea {
    border: none;
}
QStatusBar {
    background-color: #1e1e1e;
    color: #888888;
}
QDockWidget {
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
}
QDockWidget::title {
    background-color: #1e1e1e;
    padding: 8px;
    font-weight: bold;
}
"""


class CameraWidget(QWidget):
    """Widget displaying a single camera feed with controls."""
    
    def __init__(self, cam_id: str, recorder, parent=None):
        super().__init__(parent)
        self.cam_id = cam_id
        self.recorder = recorder
        
        self.setup_ui()
        
        # Timer for frame updates (30ms = ~33 FPS)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)
    
    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)
        
        # Header with camera name and FPS
        header = QHBoxLayout()
        self.name_label = QLabel(f"📷 {self.recorder.name}")
        self.name_label.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.fps_label = QLabel("FPS: --")
        self.fps_label.setStyleSheet("color: #00ff00;")
        header.addWidget(self.name_label)
        header.addStretch()
        header.addWidget(self.fps_label)
        layout.addLayout(header)
        
        # Video frame display
        self.video_label = QLabel()
        self.video_label.setMinimumSize(320, 240)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: #000000; border-radius: 4px;")
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.video_label)
        
        # Status indicator
        self.status_label = QLabel("Idle")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("color: #888888; font-size: 12px;")
        layout.addWidget(self.status_label)
        
        # Control buttons
        btn_layout = QHBoxLayout()
        
        self.rec_btn = QPushButton("🔴 Record")
        self.rec_btn.setObjectName("recButton")
        self.rec_btn.clicked.connect(self.start_recording)
        
        self.pause_btn = QPushButton("⏸ Pause")
        self.pause_btn.setObjectName("pauseButton")
        self.pause_btn.clicked.connect(self.toggle_pause)
        
        self.stop_btn = QPushButton("⬛ Stop")
        self.stop_btn.setObjectName("stopButton")
        self.stop_btn.clicked.connect(self.stop_recording)
        
        btn_layout.addWidget(self.rec_btn)
        btn_layout.addWidget(self.pause_btn)
        btn_layout.addWidget(self.stop_btn)
        layout.addLayout(btn_layout)
    
    @Slot()
    def update_frame(self):
        """Update video frame from camera."""
        frame = self.recorder.get_frame()
        
        if frame is not None:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Add recording indicator
            if self.recorder.recording and not self.recorder.paused:
                cv2.circle(frame_rgb, (30, 30), 12, (255, 0, 0), -1)
            elif self.recorder.recording and self.recorder.paused:
                cv2.putText(frame_rgb, "PAUSED", (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
            # Convert to QPixmap
            h, w, ch = frame_rgb.shape
            bytes_per_line = ch * w
            q_img = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)
            
            # Scale to fit label
            scaled = pixmap.scaled(
                self.video_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.video_label.setPixmap(scaled)
        
        # Update stats
        stats = self.recorder.get_stats()
        self.fps_label.setText(f"FPS: {stats['fps_in']}")
        
        # Update status
        if self.recorder.recording:
            if self.recorder.paused:
                self.status_label.setText("⏸ Paused")
                self.status_label.setStyleSheet("color: #f39c12; font-size: 12px;")
            else:
                self.status_label.setText(f"🔴 REC: {stats['file']}")
                self.status_label.setStyleSheet("color: #e74c3c; font-size: 12px;")
        else:
            self.status_label.setText("Idle")
            self.status_label.setStyleSheet("color: #888888; font-size: 12px;")
    
    @Slot()
    def start_recording(self):
        self.recorder.start_recording()
    
    @Slot()
    def toggle_pause(self):
        if self.recorder.paused:
            self.recorder.resume_recording()
        else:
            self.recorder.pause_recording()
    
    @Slot()
    def stop_recording(self):
        self.recorder.stop_recording()
    
    def cleanup(self):
        """Stop timer when widget is destroyed."""
        self.timer.stop()


class MainWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("📹 Camera Recorder")
        self.setMinimumSize(1200, 800)
        
        # Initialize manager
        self.manager = RecordingManager()
        self.camera_widgets = {}
        
        self.setup_ui()
        self.setup_sidebar()
        self.setup_statusbar()
        self.populate_cameras()
        
        # Storage update timer
        self.storage_timer = QTimer(self)
        self.storage_timer.timeout.connect(self.update_storage)
        self.storage_timer.start(5000)  # Every 5 seconds
    
    def setup_ui(self):
        """Setup central widget with scrollable grid."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        
        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout(self.grid_widget)
        self.grid_layout.setSpacing(10)
        self.grid_layout.setContentsMargins(10, 10, 10, 10)
        
        scroll.setWidget(self.grid_widget)
        self.setCentralWidget(scroll)
    
    def setup_sidebar(self):
        """Setup sidebar dock widget."""
        dock = QDockWidget("Controls", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        dock.setFeatures(QDockWidget.DockWidgetMovable)
        
        sidebar = QWidget()
        layout = QVBoxLayout(sidebar)
        layout.setSpacing(15)
        
        # GPU Status
        gpu_status = self.manager.get_gpu_status()
        gpu_group = QGroupBox("GPU Status")
        gpu_layout = QVBoxLayout(gpu_group)
        
        if gpu_status["available"]:
            gpu_label = QLabel(f"🚀 {gpu_status['name']}")
            gpu_label.setStyleSheet("color: #00ff00; font-weight: bold;")
        else:
            gpu_label = QLabel(f"⚠️ {gpu_status['name']}")
            gpu_label.setStyleSheet("color: #f39c12; font-weight: bold;")
        gpu_layout.addWidget(gpu_label)
        layout.addWidget(gpu_group)
        
        # Global Controls
        ctrl_group = QGroupBox("Recording Controls")
        ctrl_layout = QVBoxLayout(ctrl_group)
        
        rec_all_btn = QPushButton("🔴 REC ALL")
        rec_all_btn.setObjectName("recButton")
        rec_all_btn.clicked.connect(self.rec_all)
        
        stop_all_btn = QPushButton("⬛ STOP ALL")
        stop_all_btn.setObjectName("stopButton")
        stop_all_btn.clicked.connect(self.stop_all)
        
        pause_all_btn = QPushButton("⏸ PAUSE ALL")
        pause_all_btn.setObjectName("pauseButton")
        pause_all_btn.clicked.connect(self.pause_all)
        
        resume_all_btn = QPushButton("▶ RESUME ALL")
        resume_all_btn.clicked.connect(self.resume_all)
        
        ctrl_layout.addWidget(rec_all_btn)
        ctrl_layout.addWidget(pause_all_btn)
        ctrl_layout.addWidget(resume_all_btn)
        ctrl_layout.addWidget(stop_all_btn)
        layout.addWidget(ctrl_group)
        
        # Add Camera
        add_group = QGroupBox("Add Camera")
        add_layout = QFormLayout(add_group)
        
        self.cam_name_input = QLineEdit()
        self.cam_name_input.setPlaceholderText("e.g. Office Cam")
        
        self.cam_source_input = QLineEdit()
        self.cam_source_input.setPlaceholderText("0 or rtsp://...")
        
        add_btn = QPushButton("➕ Add Camera")
        add_btn.clicked.connect(self.add_camera)
        
        add_layout.addRow("Name:", self.cam_name_input)
        add_layout.addRow("Source:", self.cam_source_input)
        add_layout.addRow(add_btn)
        layout.addWidget(add_group)
        
        # Storage
        storage_group = QGroupBox("Storage")
        storage_layout = QVBoxLayout(storage_group)
        self.storage_label = QLabel("Calculating...")
        storage_layout.addWidget(self.storage_label)
        layout.addWidget(storage_group)
        
        layout.addStretch()
        
        dock.setWidget(sidebar)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
    
    def setup_statusbar(self):
        """Setup status bar."""
        self.statusBar().showMessage(
            f"Encoder: {self.manager.get_gpu_status()['name']} | "
            f"Output: {self.manager.output_dir}"
        )
    
    def populate_cameras(self):
        """Create camera widgets in dynamic grid."""
        recorders = self.manager.get_active_recorders()
        count = len(recorders)
        
        # Calculate grid dimensions (prefer 2 columns, max 4)
        if count == 0:
            return
        elif count <= 2:
            cols = count
        elif count <= 4:
            cols = 2
        elif count <= 6:
            cols = 3
        else:
            cols = 4
        
        for idx, (cam_id, recorder) in enumerate(recorders.items()):
            row = idx // cols
            col = idx % cols
            
            widget = CameraWidget(cam_id, recorder)
            self.camera_widgets[cam_id] = widget
            self.grid_layout.addWidget(widget, row, col)
    
    def refresh_grid(self):
        """Refresh camera grid (after adding camera)."""
        # Clear existing
        for widget in self.camera_widgets.values():
            widget.cleanup()
            self.grid_layout.removeWidget(widget)
            widget.deleteLater()
        self.camera_widgets.clear()
        
        # Repopulate
        self.populate_cameras()
    
    @Slot()
    def rec_all(self):
        self.manager.start_all_recording()
        self.statusBar().showMessage("Started recording all cameras", 3000)
    
    @Slot()
    def stop_all(self):
        self.manager.stop_all_recording()
        self.statusBar().showMessage("Stopped all recordings", 3000)
    
    @Slot()
    def pause_all(self):
        self.manager.pause_all_recording()
        self.statusBar().showMessage("Paused all recordings", 3000)
    
    @Slot()
    def resume_all(self):
        self.manager.resume_all_recording()
        self.statusBar().showMessage("Resumed all recordings", 3000)
    
    @Slot()
    def add_camera(self):
        name = self.cam_name_input.text().strip()
        source = self.cam_source_input.text().strip()
        
        if not name or not source:
            QMessageBox.warning(self, "Error", "Name and Source are required.")
            return
        
        if self.manager.add_camera(name, source):
            self.cam_name_input.clear()
            self.cam_source_input.clear()
            self.refresh_grid()
            self.statusBar().showMessage(f"Added camera: {name}", 3000)
        else:
            QMessageBox.warning(self, "Error", f"Failed to add camera: {name}")
    
    @Slot()
    def update_storage(self):
        usage = get_disk_usage(self.manager.output_dir)
        self.storage_label.setText(f"📁 {usage:.2f} GB used")
    
    def closeEvent(self, event):
        """Cleanup on close."""
        for widget in self.camera_widgets.values():
            widget.cleanup()
        self.manager.close()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLE)
    
    # Set dark palette
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(30, 30, 30))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(45, 45, 45))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, Qt.white)
    palette.setColor(QPalette.Highlight, QColor(0, 120, 215))
    app.setPalette(palette)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

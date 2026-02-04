"""
Camera Recording Utilities with GPU Acceleration (NVENC).
Provides CameraRecorder and RecordingManager classes.
"""

import cv2
import time
import threading
import os
import datetime
import json
import logging
from fractions import Fraction
from typing import Optional, Dict, Any

# Import PyAV at module level for performance
import av

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(name)s] %(levelname)s: %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("Recorder")

# Constants
MAX_DURATION_MINS_DEFAULT = 10
DEFAULT_FPS = 30
RECONNECT_DELAY_SECS = 2
FPS_MEASURE_DURATION = 2.0
TIME_BASE_HZ = 90000  # MPEG standard for VFR

# Force TCP connection (critical for Huawei cameras and general RTSP stability)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


class GpuEncoder:
    """Utility class for GPU encoder detection and configuration."""
    
    # Encoder priority: NVIDIA > AMD > Intel > Software
    ENCODER_PRIORITY = [
        ('h264_nvenc', 'NVIDIA NVENC'),
        ('h264_amf', 'AMD AMF'),
        ('h264_qsv', 'Intel QuickSync'),
        ('libx264', 'CPU Software')
    ]
    
    _cached_encoder: Optional[str] = None
    _cached_name: Optional[str] = None
    
    @classmethod
    def get_best_encoder(cls) -> tuple[str, str]:
        """
        Detect and return the best available H.264 encoder.
        Returns: (encoder_name, display_name)
        """
        if cls._cached_encoder is not None:
            return cls._cached_encoder, cls._cached_name
        
        for encoder, name in cls.ENCODER_PRIORITY:
            try:
                codec = av.codec.Codec(encoder, 'w')
                if codec is not None:
                    cls._cached_encoder = encoder
                    cls._cached_name = name
                    logger.info(f"Selected encoder: {name} ({encoder})")
                    return encoder, name
            except Exception:
                continue
        
        # Fallback (should not happen if libx264 is installed)
        cls._cached_encoder = 'libx264'
        cls._cached_name = 'CPU Software'
        return cls._cached_encoder, cls._cached_name
    
    @classmethod
    def is_gpu_available(cls) -> bool:
        """Check if a hardware GPU encoder is available."""
        encoder, _ = cls.get_best_encoder()
        return encoder != 'libx264'
    
    @classmethod
    def get_encoder_options(cls, encoder: str) -> Dict[str, str]:
        """Get optimized encoding options for the given encoder."""
        if encoder == 'h264_nvenc':
            return {
                'preset': 'p4',  # Balanced preset (p1=fastest, p7=slowest)
                'tune': 'hq',    # High quality tuning
                'rc': 'vbr',     # Variable bitrate
                'cq': '28',      # Quality level (lower = better, ~45MB/min at 1440p)
                'b:v': '0',      # Let CQ control bitrate
            }
        elif encoder == 'h264_amf':
            return {
                'quality': 'balanced',
                'rc': 'vbr_latency',
            }
        elif encoder == 'h264_qsv':
            return {
                'preset': 'medium',
                'global_quality': '28',
            }
        else:  # libx264
            return {
                'crf': '28',
                'preset': 'fast',
            }


class CameraRecorder:
    """Thread-safe camera capture and recording with GPU acceleration."""
    
    def __init__(self, camera_config: Dict[str, Any], output_dir: str, 
                 max_duration_mins: int = MAX_DURATION_MINS_DEFAULT):
        self.source = camera_config.get('source', '0')
        # Handle integer source for webcams
        if isinstance(self.source, str) and self.source.isdigit():
            self.source = int(self.source)
        
        self.name = camera_config.get('name', f"Camera_{camera_config.get('id', 'Unknown')}")
        self.output_dir = output_dir
        self.max_duration_mins = max_duration_mins
        self.logger = logging.getLogger(f"Cam.{self.name}")
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.writer = None
        self.av_container = None
        self.av_stream = None
        
        self.running = False
        self.recording = False
        self.paused = False
        
        # Thread-safe frame access
        self._frame: Optional[Any] = None
        self._frame_lock = threading.Lock()
        self._writer_lock = threading.Lock()  # Protects writer operations
        self._thread: Optional[threading.Thread] = None
        
        # Stats
        self.fps_in = 0.0
        self.fps_out = 0.0
        self.frame_count_in = 0
        self.frame_count_out = 0
        self.fps_start_time = time.time()
        self.dropped_frames = 0
        self.start_record_time = 0.0
        self.current_file = ""
        self.recording_start_time = 0.0
        self.recording_frame_count = 0
        self.measured_fps: Optional[float] = None
        self.time_base: Optional[Fraction] = None
        
        # Get encoder info
        self.encoder, self.encoder_name = GpuEncoder.get_best_encoder()

    def start(self) -> None:
        """Start the capture loop in a background thread."""
        if self.running:
            return
        
        self.running = True
        # Create new thread each time (threads can't be restarted)
        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()
        self.logger.info(f"Camera thread started (encoder: {self.encoder_name})")

    def stop(self) -> None:
        """Stop capture and recording."""
        self.recording = False
        self.paused = False
        self.running = False
        
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self._close_writer()

    def start_recording(self) -> None:
        """Enable recording flag."""
        if not self.recording:
            self.recording = True
            self.paused = False
            self.start_record_time = time.time()
            self.logger.info("Recording requested")

    def stop_recording(self) -> None:
        """Disable recording flag and close current file."""
        if self.recording:
            self.recording = False
            self.paused = False
            # Wait briefly for any in-flight writes to complete
            time.sleep(0.1)
            with self._writer_lock:
                self._close_writer()
            self.logger.info("Recording stopped")

    def pause_recording(self) -> None:
        """Pause recording (stop writing frames but keep file open)."""
        if self.recording and not self.paused:
            self.paused = True
            self.logger.info("Recording paused")

    def resume_recording(self) -> None:
        """Resume recording."""
        if self.recording and self.paused:
            self.paused = False
            self.logger.info("Recording resumed")

    def get_frame(self) -> Optional[Any]:
        """Return a copy of the latest frame (thread-safe)."""
        with self._frame_lock:
            if self._frame is not None:
                return self._frame.copy()
        return None

    def get_stats(self) -> Dict[str, Any]:
        """Return dict of current stats."""
        status = "Scanning"
        if self.recording:
            status = "Paused" if self.paused else "Recording"
        
        return {
            "fps_in": f"{self.fps_in:.1f}",
            "dropped": self.dropped_frames,
            "status": status,
            "file": os.path.basename(self.current_file) if self.recording else "",
            "encoder": self.encoder_name,
            "gpu": GpuEncoder.is_gpu_available()
        }

    def _create_writer(self, width: int, height: int) -> bool:
        """Create PyAV video writer with GPU acceleration and VFR timestamps."""
        self._close_writer()
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.name}_{timestamp}.mp4"
        filepath = os.path.join(self.output_dir, filename)
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        try:
            self.av_container = av.open(filepath, 'w')
            self.av_stream = self.av_container.add_stream(self.encoder, rate=DEFAULT_FPS)
            self.av_stream.width = width
            self.av_stream.height = height
            self.av_stream.pix_fmt = 'yuv420p'
            
            # Apply encoder-specific options
            self.av_stream.options = GpuEncoder.get_encoder_options(self.encoder)
            
            # Use 90kHz time_base for high-precision VFR timestamps
            self.time_base = Fraction(1, TIME_BASE_HZ)
            self.av_stream.codec_context.time_base = self.time_base
            
            self.recording_start_time = time.time()
            self.recording_frame_count = 0
            
            self.writer = True
            self.current_file = filepath
            self.logger.info(f"Recording: {filename} ({width}x{height}) [{self.encoder_name}]")
            return True
            
        except av.FFmpegError as e:
            self.logger.error(f"Encoder error: {e}")
        except OSError as e:
            self.logger.error(f"File I/O error: {e}")
        except Exception as e:
            self.logger.error(f"Failed to create writer: {e}")
        
        self.av_container = None
        self.av_stream = None
        return False

    def _close_writer(self) -> None:
        """Close PyAV writer and finalize video."""
        if self.av_container is not None:
            try:
                # Flush encoder
                if self.av_stream:
                    for packet in self.av_stream.encode():
                        self.av_container.mux(packet)
                self.av_container.close()
                
                elapsed = time.time() - self.recording_start_time if self.recording_start_time > 0 else 0
                if elapsed > 0 and self.recording_frame_count > 0:
                    actual_fps = self.recording_frame_count / elapsed
                    self.logger.info(
                        f"Complete: {self.recording_frame_count} frames "
                        f"in {elapsed:.1f}s = {actual_fps:.1f} FPS"
                    )
                
            except OSError as e:
                self.logger.error(f"Error closing file: {e}")
            except Exception as e:
                self.logger.error(f"Error finalizing recording: {e}")
            finally:
                self.av_container = None
                self.av_stream = None
        
        self.writer = None
        self.current_file = ""

    def _write_frame(self, frame: Any) -> bool:
        """Write a single frame with real-time timestamp using PyAV."""
        # Use lock to prevent writing while closing
        if not self._writer_lock.acquire(blocking=False):
            return False  # Skip frame if writer is being closed
        
        try:
            if self.av_container is None or self.av_stream is None:
                return False
            
            av_frame = av.VideoFrame.from_ndarray(frame, format='bgr24')
            
            # Calculate PTS from wall-clock elapsed time
            elapsed = time.time() - self.recording_start_time
            av_frame.pts = int(elapsed * TIME_BASE_HZ)
            av_frame.time_base = self.time_base
            
            for packet in self.av_stream.encode(av_frame):
                self.av_container.mux(packet)
            
            self.recording_frame_count += 1
            return True
            
        except av.FFmpegError as e:
            self.logger.warning(f"Frame encode error: {e}")
        except Exception as e:
            self.logger.warning(f"Write error: {e}")
        finally:
            self._writer_lock.release()
        
        return False

    def _update_loop(self) -> None:
        """Main loop for reading and writing frames."""
        self.logger.info(f"Connecting to: {self.source}")
        
        # TCP transport is set at module level via OPENCV_FFMPEG_CAPTURE_OPTIONS
        if isinstance(self.source, str) and self.source.startswith('rtsp'):
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
        else:
            self.cap = cv2.VideoCapture(self.source)
        
        # Try to force higher resolution for webcams
        if isinstance(self.source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        
        if not self.cap.isOpened():
            self.logger.error("Failed to open camera source")
            self.running = False
            return
        
        # Get actual properties
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        fps = DEFAULT_FPS if actual_fps <= 0 or actual_fps > 240 else actual_fps
        
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.logger.info(f"Connected: {width}x{height} @ {fps}fps (reported)")
        
        # Measure real FPS
        measure_start = time.time()
        measure_frames = 0
        
        while self.running:
            ret, frame = self.cap.read()
            
            if not ret:
                self.logger.warning("Stream error. Reconnecting...")
                self.cap.release()
                time.sleep(RECONNECT_DELAY_SECS)
                # Reconnect with same settings
                if isinstance(self.source, str) and self.source.startswith('rtsp'):
                    self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
                else:
                    self.cap = cv2.VideoCapture(self.source)
                continue
            
            now = time.time()
            
            # Store frame thread-safely
            with self._frame_lock:
                self._frame = frame
            
            # Measure real FPS for first N seconds
            measure_frames += 1
            elapsed = now - measure_start
            if self.measured_fps is None and elapsed >= FPS_MEASURE_DURATION:
                self.measured_fps = measure_frames / elapsed
                self.logger.info(f"Measured real FPS: {self.measured_fps:.1f}")
            
            # FPS Stats Update (always update, even when paused)
            self.frame_count_in += 1
            if now - self.fps_start_time >= 1.0:
                self.fps_in = self.frame_count_in / (now - self.fps_start_time)
                self.frame_count_in = 0
                self.fps_start_time = now
            
            # Recording Logic
            if self.recording:
                if self.paused:
                    # Don't write frames but continue the loop
                    continue
                
                # Check for segmentation (max time elapsed)
                if self.writer and (now - self.start_record_time > (self.max_duration_mins * 60)):
                    self.logger.info("Segment limit reached. Splitting file.")
                    self._create_writer(width, height)
                    self.start_record_time = now
                
                # Create writer if needed
                if self.writer is None:
                    if not self._create_writer(width, height):
                        self.dropped_frames += 1
                        continue
                
                # Write frame
                if not self._write_frame(frame):
                    self.dropped_frames += 1


class RecordingManager:
    """Manages multiple camera recorders."""
    
    def __init__(self, config_file: str = "cameras.json", output_dir: str = "recordings"):
        self.config_file = config_file
        self.output_dir = output_dir
        self.recorders: Dict[str, CameraRecorder] = {}
        self._lock = threading.Lock()
        
        os.makedirs(self.output_dir, exist_ok=True)
        self.load_cameras()

    def load_cameras(self) -> None:
        """Load cameras from JSON config."""
        if not os.path.exists(self.config_file):
            logger.warning(f"Config file not found: {self.config_file}")
            return
        
        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                configs = json.load(f)
            
            for config in configs:
                cam_id = config.get('id')
                if cam_id not in self.recorders:
                    rec = CameraRecorder(config, self.output_dir)
                    rec.start()
                    with self._lock:
                        self.recorders[cam_id] = rec
                        
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in config: {e}")
        except IOError as e:
            logger.error(f"Error reading config: {e}")
        except Exception as e:
            logger.error(f"Error loading cameras: {e}")

    def add_camera(self, name: str, source: str) -> bool:
        """Add a new camera to config and start it."""
        new_id = f"cam_{int(time.time())}"
        
        new_config = {
            "id": new_id,
            "name": name,
            "source": source
        }
        
        # Load existing config
        configs = []
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    configs = json.load(f)
            except (json.JSONDecodeError, IOError):
                configs = []
        
        configs.append(new_config)
        
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(configs, f, indent=4)
        except IOError as e:
            logger.error(f"Error saving config: {e}")
            return False
        
        try:
            rec = CameraRecorder(new_config, self.output_dir)
            rec.start()
            with self._lock:
                self.recorders[new_id] = rec
            return True
        except Exception as e:
            logger.error(f"Error starting new camera: {e}")
            return False

    def start_all_recording(self) -> None:
        """Command all active cameras to start recording."""
        with self._lock:
            for rec in self.recorders.values():
                rec.start_recording()

    def stop_all_recording(self) -> None:
        """Command all active cameras to stop recording."""
        with self._lock:
            for rec in self.recorders.values():
                rec.stop_recording()

    def pause_all_recording(self) -> None:
        """Command all active cameras to pause recording."""
        with self._lock:
            for rec in self.recorders.values():
                rec.pause_recording()

    def resume_all_recording(self) -> None:
        """Command all active cameras to resume recording."""
        with self._lock:
            for rec in self.recorders.values():
                rec.resume_recording()

    def close(self) -> None:
        """Shutdown everything."""
        with self._lock:
            for rec in self.recorders.values():
                rec.stop()

    def get_active_recorders(self) -> Dict[str, CameraRecorder]:
        """Return a copy of the recorders dict for thread safety."""
        with self._lock:
            return dict(self.recorders)
    
    def get_gpu_status(self) -> Dict[str, Any]:
        """Return GPU encoder status information."""
        encoder, name = GpuEncoder.get_best_encoder()
        return {
            "available": GpuEncoder.is_gpu_available(),
            "encoder": encoder,
            "name": name
        }


def get_disk_usage(path: str) -> float:
    """Return used disk space in GB for the given path."""
    total_size = 0
    try:
        if os.path.exists(path):
            for dirpath, _, filenames in os.walk(path):
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    if not os.path.islink(fp):
                        total_size += os.path.getsize(fp)
    except OSError as e:
        logger.warning(f"Error calculating disk usage: {e}")
    
    return total_size / (1024 * 1024 * 1024)  # GB

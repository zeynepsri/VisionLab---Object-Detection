"""Video detection page: preview, frame-by-frame detection with progress, and export."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar,
                             QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

from app.app_context import AppContext, show_error
from app.views.image_detection import CONF_TIP, IOU_TIP
from app.widgets.charts import BarChart
from app.widgets.controls import (Card, LabeledSlider, PageHeader, SegmentedControl, info_row, make_button,
                                  page_layout)
from app.widgets.icons import set_button_icon
from app.widgets.image_viewer import ImageViewer
from app.widgets.result_table import class_colors
from app.widgets.statistics_card import MetricTile
from app.workers.video_worker import VideoDetectionWorker, VideoPlaybackWorker
from core.detection_manager import DetectionRecord
from core.errors import VisionLabError, to_user_error
from core.video_processor import VideoInfo, VideoReader, VideoSummary, read_video_info
from utils.file_handler import (VIDEO_EXTENSIONS, copy_file, format_duration, human_size, safe_stem, timestamp,
                                unique_path, video_dialog_filter)
from utils.logger import get_logger

logger = get_logger("video_page")

SOURCE_ORIGINAL, SOURCE_PROCESSED = 0, 1


class VideoDetectionPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self.info: VideoInfo | None = None
        self.processed_path: str | None = None
        self.record: DetectionRecord | None = None
        self.detector_worker: VideoDetectionWorker | None = None
        self.player: VideoPlaybackWorker | None = None
        self._position = 0

        root = page_layout(self)
        header = PageHeader("Video detection", "Detect objects in every frame of a video and export the annotated result.")
        self.browse_btn = make_button("Browse video", "upload", None, "Choose a video file")
        self.export_btn = make_button("Export video", "download", None, "Save the processed video")
        header.add_action(self.browse_btn)
        header.add_action(self.export_btn)
        root.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(20)
        root.addLayout(body, 1)

        # -- left: preview + transport + detection controls -------------- #
        left = QVBoxLayout()
        left.setSpacing(16)
        preview = Card("Preview", margins=14)
        self.source_toggle = SegmentedControl(["Original", "Processed"])
        self.source_toggle.setToolTip("Switch between the original video and the processed result")
        preview.add_header_widget(self.source_toggle)
        self.viewer = ImageViewer("Drop a video here", "or click to browse · MP4, AVI, MOV, MKV, WEBM…",
                                  icon_name="film", accepted_extensions=VIDEO_EXTENSIONS)
        preview.body.addWidget(self.viewer, 1)

        transport = QHBoxLayout()
        transport.setSpacing(12)
        self.play_btn = QPushButton()
        self.play_btn.setFixedSize(40, 36)
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_btn.setToolTip("Play / pause")
        set_button_icon(self.play_btn, "play", "text", 16)
        self.position_slider = QSlider(Qt.Orientation.Horizontal)
        self.position_slider.setToolTip("Video position")
        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setObjectName("Muted")
        transport.addWidget(self.play_btn)
        transport.addWidget(self.position_slider, 1)
        transport.addWidget(self.time_label)
        preview.body.addLayout(transport)
        left.addWidget(preview, 1)

        run_card = Card()
        run_row = QHBoxLayout()
        run_row.setSpacing(10)
        self.start_btn = make_button("Start detection", "zap", "primary", "Process every frame of the video")
        self.stop_btn = make_button("Stop", "stop", "danger", "Stop processing (the frames done so far are kept)")
        run_row.addWidget(self.start_btn)
        run_row.addWidget(self.stop_btn)
        progress_box = QVBoxLayout()
        progress_box.setSpacing(6)
        self.progress_label = QLabel("Load a video to begin")
        self.progress_label.setObjectName("Muted")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        progress_box.addWidget(self.progress_label)
        progress_box.addWidget(self.progress)
        run_row.addSpacing(8)
        run_row.addLayout(progress_box, 1)
        run_card.body.addLayout(run_row)
        left.addWidget(run_card)
        body.addLayout(left, 1)

        # -- right: info + stats + settings ---------------------------------- #
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(390)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_body = QWidget()
        right_body.setObjectName("ScrollBody")
        right = QVBoxLayout(right_body)
        right.setContentsMargins(0, 0, 6, 0)
        right.setSpacing(16)
        scroll.setWidget(right_body)

        info_card = Card("Video information")
        self.info_values: dict[str, QLabel] = {}
        for key, label in (("name", "File"), ("resolution", "Resolution"), ("fps", "Frame rate"),
                           ("duration", "Duration"), ("frames", "Frames"), ("size", "File size")):
            row, value = info_row(label)
            self.info_values[key] = value
            info_card.body.addWidget(row)
        right.addWidget(info_card)

        stats_card = Card("Processing statistics")
        grid = QGridLayout()
        grid.setSpacing(8)
        self.fps_tile = MetricTile("Processing FPS", "—", "Frames analysed per second")
        self.frames_tile = MetricTile("Frames processed", "0", "Frames analysed so far")
        self.objects_tile = MetricTile("Objects in frame", "0", "Objects detected in the current frame")
        self.total_tile = MetricTile("Objects found", "0",
                                     "Estimated distinct objects: the highest number of each class seen at "
                                     "the same time")
        for i, tile in enumerate((self.fps_tile, self.frames_tile, self.objects_tile, self.total_tile)):
            grid.addWidget(tile, i // 2, i % 2)
        stats_card.body.addLayout(grid)
        self.detections_label = QLabel("Total detections across all frames: 0")
        self.detections_label.setObjectName("Dim")
        stats_card.body.addWidget(self.detections_label)
        chart_title = QLabel("Objects per class")
        chart_title.setObjectName("CardTitle")
        chart_title.setToolTip("Most objects of each class visible in a single frame")
        stats_card.body.addWidget(chart_title)
        self.chart = BarChart(auto_height=True, empty_text="Statistics appear during processing")
        self.chart.set_data({})
        stats_card.body.addWidget(self.chart)
        right.addWidget(stats_card)

        settings_card = Card("Detection settings", "Changes apply immediately, even while processing")
        self.conf_slider = LabeledSlider("Confidence threshold", ctx.settings.confidence, 0.01, 1.0, tooltip=CONF_TIP)
        self.iou_slider = LabeledSlider("IoU threshold", ctx.settings.iou, 0.05, 1.0, tooltip=IOU_TIP)
        settings_card.body.addWidget(self.conf_slider)
        settings_card.body.addWidget(self.iou_slider)
        right.addWidget(settings_card)
        right.addStretch(1)
        body.addWidget(scroll)

        # -- wiring ----------------------------------------------------------- #
        self.browse_btn.clicked.connect(self.browse)
        self.viewer.clicked.connect(self.browse)
        self.viewer.fileDropped.connect(self.load_path)
        self.export_btn.clicked.connect(self.export)
        self.play_btn.clicked.connect(self.toggle_play)
        self.start_btn.clicked.connect(self.start_detection)
        self.stop_btn.clicked.connect(self.stop_detection)
        self.position_slider.sliderReleased.connect(self._seek_released)
        self.source_toggle.changed.connect(self._source_changed)
        self.conf_slider.valueChanged.connect(self._params_changed)
        self.iou_slider.valueChanged.connect(self._params_changed)
        ctx.settingsChanged.connect(self._sync_settings)
        ctx.themeChanged.connect(self.chart.render)
        self._synced_thresholds = (ctx.settings.confidence, ctx.settings.iou)
        self._update_controls()

    # -- helpers ---------------------------------------------------------- #
    @property
    def detecting(self) -> bool:
        return self.detector_worker is not None

    @property
    def playing(self) -> bool:
        return self.player is not None

    def _current_source(self) -> str | None:
        if self.source_toggle.current() == SOURCE_PROCESSED and self.processed_path:
            return self.processed_path
        return self.info.path if self.info else None

    def _update_controls(self) -> None:
        loaded = self.info is not None
        self.browse_btn.setEnabled(not self.detecting)
        self.start_btn.setEnabled(loaded and not self.detecting)
        self.stop_btn.setEnabled(self.detecting)
        self.export_btn.setEnabled(bool(self.processed_path) and not self.detecting)
        self.play_btn.setEnabled(loaded)
        self.position_slider.setEnabled(loaded and not self.detecting)
        self.source_toggle.setEnabled(bool(self.processed_path) and not self.detecting)
        self.source_toggle.buttons[SOURCE_PROCESSED].setEnabled(bool(self.processed_path))
        if self.detecting:
            paused = self.detector_worker.paused
            set_button_icon(self.play_btn, "play" if paused else "pause", "text", 16)
            self.play_btn.setToolTip("Resume detection" if paused else "Pause detection")
        else:
            set_button_icon(self.play_btn, "pause" if self.playing else "play", "text", 16)
            self.play_btn.setToolTip("Pause preview" if self.playing else "Play preview")

    def _sync_settings(self) -> None:
        s = self.ctx.settings
        if self._synced_thresholds != (s.confidence, s.iou):
            self._synced_thresholds = (s.confidence, s.iou)
            self.conf_slider.set_value(s.confidence)
            self.iou_slider.set_value(s.iou)

    def _params_changed(self, _value: float) -> None:
        if self.detector_worker is not None:
            self.detector_worker.set_params(self.conf_slider.value(), self.iou_slider.value())

    def _set_time_label(self, frame: int) -> None:
        if self.info is None:
            self.time_label.setText("00:00 / 00:00")
            return
        current = frame / self.info.fps if self.info.fps else 0
        self.time_label.setText(f"{format_duration(current)} / {format_duration(self.info.duration_s)}")

    # -- loading ---------------------------------------------------------- #
    def browse(self) -> None:
        if self.detecting:
            return
        start = str(Path(self.info.path).parent) if self.info else str(Path.home() / "Videos")
        path, _ = QFileDialog.getOpenFileName(self, "Select a video", start, video_dialog_filter())
        if path:
            self.load_path(path)

    def load_path(self, path: str) -> None:
        if self.detecting:
            return
        self.stop_playback()
        try:
            info, first_frame = read_video_info(path)
        except VisionLabError as exc:
            show_error(self, exc.title, exc.message)
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Opening %s failed", path)
            show_error(self, *to_user_error(exc))
            return
        self.info = info
        self.processed_path = None
        self.record = None
        self.source_toggle.set_current(SOURCE_ORIGINAL)
        self.viewer.set_frame(first_frame)
        self.position_slider.setRange(0, max(0, info.frame_count - 1))
        self.position_slider.setValue(0)
        self._position = 0
        self._set_time_label(0)
        self.info_values["name"].setText(info.name)
        self.info_values["name"].setToolTip(info.path)
        self.info_values["resolution"].setText(f"{info.width} × {info.height}")
        self.info_values["fps"].setText(f"{info.fps:.2f} fps")
        self.info_values["duration"].setText(format_duration(info.duration_s))
        self.info_values["frames"].setText(f"{info.frame_count:,}" if info.frame_count else "Unknown")
        self.info_values["size"].setText(human_size(Path(path).stat().st_size))
        self._reset_stats()
        self.progress_label.setText("Ready. Press “Start detection” to process the video.")
        self._update_controls()

    def _reset_stats(self) -> None:
        self.progress.setValue(0)
        self.fps_tile.set_value("—")
        self.frames_tile.set_value("0")
        self.objects_tile.set_value("0")
        self.total_tile.set_value("0")
        self.detections_label.setText("Total detections across all frames: 0")
        self.chart.set_data({})

    # -- playback (preview) --------------------------------------------------- #
    def toggle_play(self) -> None:
        if self.detecting:
            worker = self.detector_worker
            if worker.paused:
                worker.resume()
                self.progress_label.setText("Processing…")
            else:
                worker.pause()
                self.progress_label.setText("Paused. Press play to continue.")
            self._update_controls()
            return
        if self.playing:
            self.stop_playback()
        else:
            self.start_playback()

    def start_playback(self) -> None:
        source = self._current_source()
        if source is None:
            return
        start = self._position
        if self.info and start >= max(0, self.info.frame_count - 2):
            start = 0  # restart from the beginning when at the end
        player = VideoPlaybackWorker(source, start)
        player.frameAvailable.connect(self._show_player_frame)
        player.position.connect(self._on_position)
        player.failed.connect(self._on_failed)
        player.finished.connect(self._player_finished)
        self.player = player
        player.start()
        self._update_controls()

    def stop_playback(self) -> None:
        player, self.player = self.player, None
        if player is not None:
            player.stop()
            player.wait(3000)
        self._update_controls()

    def _player_finished(self) -> None:
        # Identify the worker via sender(): a stale "finished" from a previous player
        # must never clear a newer one.
        player = self.sender()
        if player is None:
            return
        if player is self.player:
            self.player = None
        player.deleteLater()
        self._update_controls()

    def _show_player_frame(self) -> None:
        if self.player is not None:
            frame = self.player.frames.take()
            if frame is not None:
                self.viewer.set_frame(frame)

    def _on_position(self, index: int, total: int) -> None:
        if self.player is None or self.player is not self.sender():
            return  # late signal from a stopped player
        self._position = index
        if not self.position_slider.isSliderDown():
            self.position_slider.setValue(index)
        self._set_time_label(index)

    def _seek_released(self) -> None:
        value = self.position_slider.value()
        self._position = value
        self._set_time_label(value)
        if self.player is not None:
            self.player.seek(value)
            return
        self._show_frame_at(value)

    def _show_frame_at(self, index: int) -> None:
        source = self._current_source()
        if source is None:
            return
        try:
            with VideoReader(source) as reader:
                reader.seek(index)
                frame = reader.read()
            if frame is not None:
                self.viewer.set_frame(frame)
        except VisionLabError as exc:
            logger.warning("Seek failed: %s", exc)

    def _source_changed(self, _index: int) -> None:
        was_playing = self.playing
        self.stop_playback()
        self._show_frame_at(self._position)
        if was_playing:
            self.start_playback()

    # -- detection -------------------------------------------------------- #
    def start_detection(self) -> None:
        if self.info is None or self.detecting:
            return
        self.stop_playback()
        self._reset_stats()
        output = self.ctx.manager.paths.cache_dir / f"{safe_stem(self.info.name)}_{timestamp()}.mp4"
        self.processed_path = None
        self.source_toggle.set_current(SOURCE_ORIGINAL)
        worker = VideoDetectionWorker(self.ctx.manager, self.info.path, str(output),
                                      self.conf_slider.value(), self.iou_slider.value())
        worker.status.connect(self._on_status)
        worker.frameAvailable.connect(self._show_detection_frame)
        worker.progress.connect(self._on_progress)
        worker.finishedOk.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._detection_finished)
        self.detector_worker = worker
        self.viewer.set_loading(True, "Preparing…")
        worker.start()
        self._update_controls()

    def _on_failed(self, title: str, message: str) -> None:
        show_error(self, title, message)

    def stop_detection(self) -> None:
        if self.detector_worker is not None:
            self.progress_label.setText("Stopping…")
            self.detector_worker.stop()

    def _on_status(self, text: str) -> None:
        self.progress_label.setText(text)
        if text.startswith("Loading"):
            self.viewer.set_loading(True, text)

    def _show_detection_frame(self) -> None:
        if self.detector_worker is None:
            return
        frame = self.detector_worker.frames.take()
        if frame is not None:
            self.viewer.set_loading(False)
            self.viewer.set_frame(frame)

    def _on_progress(self, p: dict) -> None:
        total = p["total"] or 0
        frame = p["frame"]
        if total:
            self.progress.setValue(int(1000 * frame / total))
            self.position_slider.setValue(min(frame, total - 1))
        self._position = frame
        self._set_time_label(frame)
        fps = p["fps"]
        remaining = (total - frame) / fps if fps > 0 and total else 0
        if not (self.detector_worker and self.detector_worker.paused):
            eta = f" · about {format_duration(remaining)} left" if remaining else ""
            pct = f" ({100 * frame / total:.0f}%)" if total else ""
            self.progress_label.setText(f"Frame {frame:,} of {total:,}{pct}{eta}")
        self.fps_tile.set_value(f"{fps:.1f}")
        self.frames_tile.set_value(f"{frame:,}")
        self.objects_tile.set_value(str(p["objects"]))
        self.total_tile.set_value(str(p["estimated_objects"]))
        self.detections_label.setText(f"Total detections across all frames: {p['total_detections']:,}")
        self.chart.set_data(p["peaks"], class_colors(p["class_ids"]))

    def _on_done(self, summary: VideoSummary) -> None:
        stats = summary.stats
        self.processed_path = summary.output_path
        if self.info is not None and summary.frames_processed:
            self.record = self.ctx.add_record(DetectionRecord(
                source_type="video", source_name=self.info.name, objects=stats.estimated_objects,
                counts_by_class=stats.peaks_sorted, total_detections=stats.total_detections,
                frames=summary.frames_processed, processing_ms=round(stats.avg_inference_ms, 1),
                duration_s=round(summary.elapsed_s, 1), model=self.ctx.settings.model_name))
        self.chart.set_data(stats.peaks_sorted, class_colors(stats.class_ids))
        self.total_tile.set_value(str(stats.estimated_objects))
        self.frames_tile.set_value(f"{summary.frames_processed:,}")
        self.detections_label.setText(f"Total detections across all frames: {stats.total_detections:,}")
        if summary.completed:
            self.progress.setValue(1000)
            self.progress_label.setText(f"Done: {summary.frames_processed:,} frames in "
                                        f"{format_duration(summary.elapsed_s)}. Export the result or preview it.")
            self.ctx.notify.emit("success", "Video processed",
                                 f"{stats.estimated_objects} objects found in {summary.frames_processed:,} frames.")
        else:
            self.progress_label.setText(f"Stopped after {summary.frames_processed:,} frames. "
                                        "The partial result can be exported.")
            self.ctx.notify.emit("info", "Detection stopped",
                                 f"{summary.frames_processed:,} frames were processed and can be exported.")

    def _detection_finished(self) -> None:
        self.viewer.set_loading(False)
        if self.detector_worker is not None:
            self.detector_worker.deleteLater()
            self.detector_worker = None
        if self.processed_path:
            self.source_toggle.set_current(SOURCE_PROCESSED)
            self._position = 0
            self.position_slider.setValue(0)
            self._set_time_label(0)
        elif self.progress_label.text().startswith(("Loading", "Processing", "Preparing", "Stopping")):
            self.progress_label.setText("Detection did not complete.")
        self._update_controls()

    # -- export ----------------------------------------------------------- #
    def export(self) -> None:
        if not self.processed_path or self.info is None:
            return
        ext = Path(self.processed_path).suffix
        suggested = unique_path(self.ctx.export_dir / f"{safe_stem(self.info.name)}_detected{ext}")
        path, _ = QFileDialog.getSaveFileName(self, "Export processed video", str(suggested),
                                              f"Video (*{ext})")
        if not path:
            return
        if Path(path).suffix.lower() != ext:
            path = str(Path(path).with_suffix(ext))
        try:
            saved = copy_file(self.processed_path, path)
        except VisionLabError as exc:
            show_error(self, exc.title, exc.message)
            return
        if self.record is not None:
            self.ctx.set_record_output(self.record.id, str(saved))
        self.ctx.notify.emit("success", "Video exported", str(saved))

    # -- lifecycle -------------------------------------------------------- #
    def hideEvent(self, event) -> None:  # noqa: N802
        if not event.spontaneous():
            self.stop_playback()  # don't keep decoding a video nobody is watching
        super().hideEvent(event)

    def shutdown(self) -> None:
        self.stop_playback()
        if self.detector_worker is not None:
            self.detector_worker.stop()
            self.detector_worker.wait(10000)

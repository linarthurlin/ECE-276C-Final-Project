"""Streaming FFmpeg H.264 video encoder with OpenCV fallback."""

from __future__ import annotations

from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np


class StreamingVideoWriter:
    """Stream raw RGBA frames directly to FFmpeg H.264 without temp PNGs."""

    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        *,
        fps: int = 10,
        crf: int = 18,
        preset: str = "medium",
        pixel_format: str = "yuv420p",
    ) -> None:
        self.output_path = output_path
        self.partial_path = output_path.with_suffix(".partial.mp4")
        self.width = width
        self.height = height
        self.fps = fps
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.partial_path.exists():
            self.partial_path.unlink()

        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        self._frame_count = 0
        self.backend = "ffmpeg-h264"

        try:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_exe,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                pixel_format,
                "-crf",
                str(crf),
                "-preset",
                preset,
                "-movflags",
                "+faststart",
                str(self.partial_path),
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            self.backend = "opencv-mp4v"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.partial_path), fourcc, float(fps), (width, height)
            )

    def write_rgba(self, rgba_bytes: bytes) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(rgba_bytes)
        elif self._cv_writer is not None:
            arr = np.frombuffer(rgba_bytes, dtype=np.uint8).reshape(
                self.height, self.width, 4
            )
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            self._cv_writer.write(bgr)
        self._frame_count += 1

    def close(self) -> Path:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            rc = self._proc.wait()
            if rc != 0:
                raise RuntimeError(f"FFmpeg exited with code {rc}")
        if self._cv_writer is not None:
            self._cv_writer.release()
        if not self.partial_path.exists() or self._frame_count == 0:
            raise RuntimeError("Video writer produced no frames")
        self.partial_path.replace(self.output_path)
        return self.output_path

    def __enter__(self) -> StreamingVideoWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            if self._proc is not None:
                self._proc.kill()
                self._proc.wait()
            if self._cv_writer is not None:
                self._cv_writer.release()
            if self.partial_path.exists():
                self.partial_path.unlink()
        else:
            self.close()

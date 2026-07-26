"""
face_cropper.py
================
Production-grade face cropping utility for deep-learning dataset preprocessing.

Given an arbitrary input image (any resolution, any number of people, any
framing from close-up to full-body), this module detects the most relevant
human face, computes a square crop window around it with sensible margins
for hair / chin / neck, and resizes the result to a requested square
output resolution using high-quality interpolation -- without ever
stretching, squeezing, or distorting the image.

Dependencies: opencv-python, numpy, mediapipe (any current version, e.g.
0.10.35). Uses MediaPipe's newer Task-based Face Detector API
(`mediapipe.tasks.python.vision.FaceDetector`), which replaced the legacy
`mp.solutions.face_detection` API removed in mediapipe>=0.10.15. The two
required .tflite model files (short-range and full-range BlazeFace) are
downloaded automatically on first run and cached locally.

    pip install opencv-python numpy mediapipe
"""

from __future__ import annotations

import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Model management (Task API requires local .tflite model files)
# --------------------------------------------------------------------------- #

_MODEL_CACHE_DIR = Path(
    os.environ.get("MEDIAPIPE_MODEL_CACHE", Path.home() / ".cache" / "mediapipe_models")
)

_MODEL_URLS = {
    "short_range": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    ),
    "full_range": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_full_range/float16/1/blaze_face_full_range.tflite"
    ),
}


def _get_model_path(model_name: str) -> str:
    """
    Return a local filesystem path to the requested BlazeFace .tflite model,
    downloading it into a local cache directory the first time it's needed.
    """
    _MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = _MODEL_CACHE_DIR / f"{model_name}.tflite"

    if not dest_path.exists() or dest_path.stat().st_size == 0:
        url = _MODEL_URLS[model_name]
        logger.info("Downloading MediaPipe model '%s' from %s", model_name, url)
        tmp_path = dest_path.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(dest_path)

    return str(dest_path)


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class FaceDetection:
    """A single detected face in pixel coordinates (relative to the source image)."""

    x_min: int
    y_min: int
    width: int
    height: int
    confidence: float

    @property
    def x_max(self) -> int:
        return self.x_min + self.width

    @property
    def y_max(self) -> int:
        return self.y_min + self.height

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x_min + self.width / 2.0, self.y_min + self.height / 2.0)


class NoFaceDetectedError(RuntimeError):
    """Raised when no face can be found in the supplied image."""


# --------------------------------------------------------------------------- #
# Face detection
# --------------------------------------------------------------------------- #

def _detect_faces(
    image_rgb: np.ndarray,
    min_confidence: float = 0.5,
) -> list[FaceDetection]:
    """
    Detect faces in an RGB image using MediaPipe's Face Detection model.

    MediaPipe's short/full-range BlazeFace models handle rotated heads,
    side profiles, small faces, and partial occlusion far better than
    Haar cascades, while staying dependency-light compared to
    RetinaFace/InsightFace (which require heavier ONNX/torch stacks).

    Args:
        image_rgb: Input image as an RGB numpy array (H, W, 3).
        min_confidence: Minimum detection confidence to keep a face.

    Returns:
        A list of FaceDetection objects, one per detected face.
    """
    height, width = image_rgb.shape[:2]
    detections: list[FaceDetection] = []

    # image_rgb must be a contiguous uint8 array for mp.Image.
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb))

    # "full_range" model is better for smaller / farther faces, "short_range"
    # is better for close-up faces -- we run both passes and merge results
    # (mirrors the old model_selection=1/0 dual-pass behavior).
    for model_name in ("full_range", "short_range"):
        model_path = _get_model_path(model_name)

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=min_confidence,
            running_mode=mp_vision.RunningMode.IMAGE,
        )

        with mp_vision.FaceDetector.create_from_options(options) as detector:
            result = detector.detect(mp_image)
            if not result.detections:
                continue

            for det in result.detections:
                box = det.bounding_box  # already absolute pixel coords
                confidence = det.categories[0].score if det.categories else 0.0

                x_min = int(round(box.origin_x))
                y_min = int(round(box.origin_y))
                box_width = int(round(box.width))
                box_height = int(round(box.height))

                # Clamp to image bounds -- MediaPipe can return slightly
                # out-of-frame boxes near edges.
                x_min = max(0, x_min)
                y_min = max(0, y_min)
                box_width = min(box_width, width - x_min)
                box_height = min(box_height, height - y_min)

                if box_width <= 0 or box_height <= 0:
                    continue

                detections.append(
                    FaceDetection(x_min, y_min, box_width, box_height, confidence)
                )

    return _deduplicate_detections(detections)


def _deduplicate_detections(
    detections: list[FaceDetection],
    iou_threshold: float = 0.5,
) -> list[FaceDetection]:
    """
    Merge duplicate detections (from running two MediaPipe model passes)
    using simple greedy Non-Maximum Suppression on IoU.
    """
    if not detections:
        return []

    detections_sorted = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[FaceDetection] = []

    for candidate in detections_sorted:
        if all(_iou(candidate, existing) < iou_threshold for existing in kept):
            kept.append(candidate)

    return kept


def _iou(a: FaceDetection, b: FaceDetection) -> float:
    """Intersection-over-union of two face boxes."""
    inter_x_min = max(a.x_min, b.x_min)
    inter_y_min = max(a.y_min, b.y_min)
    inter_x_max = min(a.x_max, b.x_max)
    inter_y_max = min(a.y_max, b.y_max)

    inter_width = max(0, inter_x_max - inter_x_min)
    inter_height = max(0, inter_y_max - inter_y_min)
    inter_area = inter_width * inter_height

    union_area = a.area + b.area - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


# --------------------------------------------------------------------------- #
# Face selection
# --------------------------------------------------------------------------- #

def _select_best_face(
    faces: Sequence[FaceDetection],
    image_shape: tuple[int, int],
) -> FaceDetection:
    """
    Choose the single most relevant face when multiple are detected.

    Priority (highest weight first):
      1. Largest face area (the primary subject is usually the biggest face)
      2. Highest detection confidence
      3. Closest to the image center

    We combine these into a single sort key rather than a hard cascade,
    normalizing each factor to comparable ranges so that area dominates
    but confidence and centrality still break close ties sensibly.
    """
    height, width = image_shape[:2]
    image_center = (width / 2.0, height / 2.0)
    max_possible_area = float(width * height)
    max_possible_distance = float(np.hypot(width, height))

    def sort_key(face: FaceDetection) -> tuple[float, float, float]:
        normalized_area = face.area / max_possible_area
        normalized_confidence = face.confidence
        cx, cy = face.center
        distance_to_center = np.hypot(cx - image_center[0], cy - image_center[1])
        normalized_centrality = 1.0 - (distance_to_center / max_possible_distance)
        return (normalized_area, normalized_confidence, normalized_centrality)

    return max(faces, key=sort_key)


# --------------------------------------------------------------------------- #
# Crop window computation
# --------------------------------------------------------------------------- #

def _compute_crop_window(
    face: FaceDetection,
    image_shape: tuple[int, int],
    top_margin_ratio: float = 0.35,
    bottom_margin_ratio: float = 0.45,
    side_margin_ratio: float = 0.25,
) -> tuple[int, int, int, int]:
    """
    Expand the raw face bounding box into a square crop window that
    includes hair, ears, forehead, chin, and a bit of neck/shoulder --
    a "profile photo" style crop rather than a tight face-only crop.

    Margins are expressed as a fraction of the face box's own
    width/height, then the box is grown to a square, then clamped
    (and shifted, not padded) to stay inside the image.

    Returns:
        (x_min, y_min, x_max, y_max) integer pixel coordinates of the
        square crop window.
    """
    image_height, image_width = image_shape[:2]

    # 1. Expand asymmetrically: more room above (hair) and below (chin/neck)
    #    than to the sides.
    expanded_x_min = face.x_min - side_margin_ratio * face.width
    expanded_x_max = face.x_max + side_margin_ratio * face.width
    expanded_y_min = face.y_min - top_margin_ratio * face.height
    expanded_y_max = face.y_max + bottom_margin_ratio * face.height

    box_width = expanded_x_max - expanded_x_min
    box_height = expanded_y_max - expanded_y_min

    # 2. Force a square crop by growing the shorter side around the
    #    same center point (never shrinking -- we only ever expand).
    side_length = max(box_width, box_height)
    center_x = (expanded_x_min + expanded_x_max) / 2.0
    center_y = (expanded_y_min + expanded_y_max) / 2.0

    # 3. Bias the vertical center upward slightly so the eyes end up in
    #    the upper third of the final crop rather than dead center --
    #    this matches conventional profile-photo composition.
    #    We do this by shifting the window's vertical center up by a
    #    fraction of the side length before squaring it off.
    vertical_bias = 0.08 * side_length
    center_y -= vertical_bias

    half = side_length / 2.0
    x_min = center_x - half
    x_max = center_x + half
    y_min = center_y - half
    y_max = center_y + half

    # 4. Clamp to image bounds by *shifting* the window (preserving its
    #    size) rather than padding with black pixels wherever possible.
    if x_min < 0:
        x_max -= x_min  # shift right
        x_min = 0
    if y_min < 0:
        y_max -= y_min  # shift down
        y_min = 0
    if x_max > image_width:
        x_min -= (x_max - image_width)  # shift left
        x_max = image_width
    if y_max > image_height:
        y_min -= (y_max - image_height)  # shift up
        y_max = image_height

    # 5. Final clamp: if the square window is simply larger than the
    #    image itself, clip it to the image and accept a slightly
    #    smaller (still square, as close as possible) crop.
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(image_width, x_max)
    y_max = min(image_height, y_max)

    # Re-square after clamping, in case the image itself isn't square
    # and one axis got clipped more than the other.
    final_width = x_max - x_min
    final_height = y_max - y_min
    final_side = min(final_width, final_height)

    # Recenter a final_side x final_side box within the clamped region.
    excess_x = final_width - final_side
    excess_y = final_height - final_side
    x_min += excess_x / 2.0
    y_min += excess_y / 2.0
    x_max = x_min + final_side
    y_max = y_min + final_side

    return int(round(x_min)), int(round(y_min)), int(round(x_max)), int(round(y_max))


# --------------------------------------------------------------------------- #
# Resize
# --------------------------------------------------------------------------- #

def _resize_high_quality(
    image: np.ndarray,
    target_size: tuple[int, int],
    sharpen_amount: float = 0.6,
) -> np.ndarray:
    """
    Resize a (square) cropped image to the requested output size using
    interpolation appropriate to the resize direction:
      - INTER_AREA when shrinking (best anti-aliasing for downscaling)
      - INTER_LANCZOS4 when enlarging (sharper than plain cubic)

    Since the crop window is already square and the target size is
    square, this never distorts the aspect ratio.

    When shrinking, a mild unsharp-mask pass is applied afterward.
    INTER_AREA is deliberately soft (that's what makes it good at
    anti-aliasing), so squeezing a large crop -- e.g. a 1500x1500 face
    region from a 3200x3200 photo -- down to a small fixed output size
    (224x224, 512x512, etc.) can look noticeably softer/blurrier than
    the source. The unsharp mask recovers perceived edge contrast/detail
    without introducing the ringing artifacts a naive sharpen kernel
    would. Set sharpen_amount=0 to disable.
    """
    current_height, current_width = image.shape[:2]
    target_width, target_height = target_size

    is_shrinking = target_width < current_width or target_height < current_height
    interpolation = cv2.INTER_AREA if is_shrinking else cv2.INTER_LANCZOS4

    resized = cv2.resize(image, (target_width, target_height), interpolation=interpolation)

    if is_shrinking and sharpen_amount > 0:
        blurred = cv2.GaussianBlur(resized, (0, 0), sigmaX=1.0)
        resized = cv2.addWeighted(
            resized, 1.0 + sharpen_amount, blurred, -sharpen_amount, 0
        )

    return resized


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def crop_face(
    path: str,
    output_aspect_ratio: tuple[int, int] = (224, 224),
    min_confidence: float = 0.5,
    top_margin_ratio: float = 0.35,
    bottom_margin_ratio: float = 0.45,
    side_margin_ratio: float = 0.25,
    sharpen_amount: float = 0.6,
) -> np.ndarray:
    """
    Detect the primary face in an image and return a square, well-framed
    crop resized to `output_aspect_ratio`.

    Args:
        path: Path to the source image (any resolution, any orientation).
        output_aspect_ratio: (width, height) of the desired square output,
            e.g. (224, 224), (512, 512), (640, 640). Only square sizes are
            meaningful here since the crop window itself is always square.
        min_confidence: Minimum MediaPipe detection confidence to accept a face.
        top_margin_ratio: Extra headroom above the face, as a fraction of
            face height (hair/forehead).
        bottom_margin_ratio: Extra room below the face, as a fraction of
            face height (chin/neck/shoulders).
        side_margin_ratio: Extra room left/right of the face, as a fraction
            of face width (ears/hair).
        sharpen_amount: Strength of the post-downscale unsharp mask (0
            disables it). Only applied when the crop is being shrunk to
            `output_aspect_ratio`; irrelevant when enlarging. Raise this
            (e.g. 0.8-1.0) for even crisper output, or set to 0 for a
            perfectly smooth/soft look.

    Returns:
        An RGB numpy array of shape (output_aspect_ratio[1], output_aspect_ratio[0], 3).

    Raises:
        FileNotFoundError: If `path` does not point to a readable image.
        NoFaceDetectedError: If no face could be detected in the image.
    """
    image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image at path: {path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    faces = _detect_faces(image_rgb, min_confidence=min_confidence)
    if not faces:
        raise NoFaceDetectedError(f"No face detected in image: {path}")

    best_face = _select_best_face(faces, image_rgb.shape)

    x_min, y_min, x_max, y_max = _compute_crop_window(
        best_face,
        image_rgb.shape,
        top_margin_ratio=top_margin_ratio,
        bottom_margin_ratio=bottom_margin_ratio,
        side_margin_ratio=side_margin_ratio,
    )

    # Slice without copying more than necessary; cv2.resize below will
    # produce the final owned array.
    cropped = image_rgb[y_min:y_max, x_min:x_max]

    if cropped.size == 0:
        raise NoFaceDetectedError(
            f"Computed crop window was empty for image: {path}"
        )

    output = _resize_high_quality(cropped, tuple(output_aspect_ratio), sharpen_amount=sharpen_amount)
    return output


def crop_face_safe(
    path: str,
    output_aspect_ratio: tuple[int, int] = (224, 224),
    **kwargs,
) -> Optional[np.ndarray]:
    """
    Convenience wrapper around `crop_face` that returns None instead of
    raising when no face is found -- useful for batch dataset pipelines
    that want to skip bad images rather than crash.
    """
    try:
        return crop_face(path, output_aspect_ratio, **kwargs)
    except NoFaceDetectedError as exc:
        logger.warning(str(exc))
        return None


# --------------------------------------------------------------------------- #
# Saving (format-aware)
# --------------------------------------------------------------------------- #

def save_image(image_rgb: np.ndarray, output_path: str, jpeg_quality: int = 95) -> None:
    """
    Save an RGB image to disk, choosing encode parameters based on the
    output file's extension so PNG, JPG, WEBP, BMP, etc. are all handled
    correctly (cv2.imwrite infers format from the extension itself, but
    without explicit params PNG gets over-compressed and JPG gets a
    mediocre default quality).

    Args:
        image_rgb: RGB numpy array to save.
        output_path: Destination path; its extension determines the
            output format (.jpg/.jpeg, .png, .webp, .bmp, ...).
        jpeg_quality: JPEG quality 0-100 (only used for .jpg/.jpeg output).
    """
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ext = Path(output_path).suffix.lower()

    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    elif ext == ".png":
        # 0 = fastest/largest, 9 = smallest/slowest; compression is
        # lossless either way, so this doesn't affect image quality.
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, jpeg_quality]
    else:
        params = []

    success = cv2.imwrite(output_path, image_bgr, params)
    if not success:
        raise IOError(f"Failed to write image to: {output_path}")


# --------------------------------------------------------------------------- #
# Example usage
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # ----------------------------------------------------------------- #
    # EDIT THESE VARIABLES
    # ----------------------------------------------------------------- #
    INPUT_PATH = "/home/silvy_linux/Pictures/9622468.jpg"            # path to the source image
    OUTPUT_DIR = "/home/silvy_linux/Pictures/cropped images/"           # folder to save the cropped result in
    OUTPUT_ASPECT_RATIO = (512, 512)    # (width, height) of the output image
    # ----------------------------------------------------------------- #

    input_path_obj = Path(INPUT_PATH)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep the same format as the input (e.g. .png stays .png, .jpg stays .jpg).
    output_path = output_dir / f"{input_path_obj.stem}_cropped{input_path_obj.suffix}"

    result_rgb = crop_face(INPUT_PATH, output_aspect_ratio=OUTPUT_ASPECT_RATIO)
    save_image(result_rgb, str(output_path))
    print(f"Saved cropped face: {output_path} ({result_rgb.shape[1]}x{result_rgb.shape[0]})")

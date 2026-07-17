"""File-based face identification for arbitrary uploaded media.

This is an ADDITIVE module that lets callers face-identify an arbitrary media
file (video or image) that is *not* a Stash scene -- e.g. rendered media from
the remix publish pipeline. It reuses the exact same detection -> embedding ->
match-against-the-DB machinery as ``/identify/scene`` (see
``identification_router.identify_scene``) but sources frames from a local temp
file instead of a Stash stream.

Isolation guarantees (deliberate):

* It NEVER touches the ``fingerprint_generation`` job queue, the whole-library
  scan, or any persisted fingerprint -- it is a synchronous, one-off, in-memory
  identification. Nothing here writes to ``stash_sense.db``.
* It shares no mutable state with the running face pass. The only shared object
  is the read-only, thread-safe ``FaceRecognizer`` (ONNX inference), which the
  scene path already calls concurrently.
* The heavy CPU/GPU work lives in plain synchronous functions here so the caller
  can offload them to a threadpool (``asyncio.to_thread``), keeping the event
  loop -- and therefore ``/health`` (the k8s liveness probe) -- responsive.

Heavy imports (recognizer / scene_matcher / matching) are done lazily inside the
functions so this module imports cheaply under the CI test harness (which mocks
the ML C-extensions).
"""

import json
import logging
import subprocess
from typing import Optional

logger = logging.getLogger(__name__)


# Container/extension hints for media-type inference. Probing is the source of
# truth; these are only used as a fast, cheap first guess.
VIDEO_EXTENSIONS = {
    ".mp4", ".m4v", ".webm", ".mov", ".mkv", ".avi", ".wmv", ".flv",
    ".mpg", ".mpeg", ".ts", ".m2ts", ".3gp", ".ogv",
}
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif",
    ".heic", ".heif",
}


def infer_media_type(
    content_type: Optional[str],
    filename: Optional[str],
) -> Optional[str]:
    """Best-effort media-type guess from content-type then file extension.

    Returns ``"video"``, ``"image"`` or ``None`` when it cannot be determined
    (in which case the caller should probe the bytes on disk).
    """
    ct = (content_type or "").lower().strip()
    if ct.startswith("video/"):
        return "video"
    if ct.startswith("image/"):
        return "image"

    name = (filename or "").lower().strip()
    dot = name.rfind(".")
    if dot != -1:
        ext = name[dot:]
        if ext in VIDEO_EXTENSIONS:
            return "video"
        if ext in IMAGE_EXTENSIONS:
            return "image"

    return None


def probe_duration_sec(
    path: str,
    ffprobe_path: str = "ffprobe",
) -> Optional[float]:
    """Probe a media file's duration in seconds via ffprobe.

    Returns ``None`` if ffprobe is unavailable, the file is not decodable, or it
    reports no duration. Never raises.
    """
    try:
        result = subprocess.run(
            [
                ffprobe_path,
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json",
                path,
            ],
            capture_output=True,
            timeout=30,
            text=True,
        )
        if result.returncode != 0 or not result.stdout:
            return None
        data = json.loads(result.stdout)
        duration = data.get("format", {}).get("duration")
        if duration is None:
            return None
        duration = float(duration)
        return duration if duration > 0 else None
    except Exception as e:  # noqa: BLE001 - probing must never crash the request
        logger.debug("ffprobe duration probe failed for %s: %s", path, e)
        return None


def probe_is_video(path: str, ffprobe_path: str = "ffprobe") -> bool:
    """Return True if ffprobe finds at least one video stream in the file."""
    try:
        result = subprocess.run(
            [
                ffprobe_path,
                "-v", "error",
                "-select_streams", "v",
                "-show_entries", "stream=codec_type",
                "-of", "json",
                path,
            ],
            capture_output=True,
            timeout=30,
            text=True,
        )
        if result.returncode != 0 or not result.stdout:
            return False
        data = json.loads(result.stdout)
        return bool(data.get("streams"))
    except Exception as e:  # noqa: BLE001
        logger.debug("ffprobe stream probe failed for %s: %s", path, e)
        return False


def _person_dicts_from_matches(pairs) -> list[dict]:
    """Deduplicate (performer_id, name, confidence) triples, keeping best conf.

    ``pairs`` is an iterable of ``(performer_id, name, confidence)`` tuples.
    Returns a list of ``{"performer_id", "name", "confidence"}`` dicts sorted by
    descending confidence, one per unique performer.
    """
    best: dict[str, dict] = {}
    for performer_id, name, confidence in pairs:
        if performer_id is None:
            continue
        conf = float(confidence) if confidence is not None else 0.0
        existing = best.get(performer_id)
        if existing is None or conf > existing["confidence"]:
            best[performer_id] = {
                "performer_id": performer_id,
                "name": name,
                "confidence": conf,
            }
    return sorted(best.values(), key=lambda p: p["confidence"], reverse=True)


def _clamp_confidence(distance: Optional[float]) -> float:
    """Cosine distance -> confidence in [0, 1] (mirrors distance_to_confidence)."""
    if distance is None:
        return 0.0
    return max(0.0, min(1.0, 1.0 - float(distance)))


def run_image_pipeline(
    recognizer,
    image,
    *,
    top_k: int,
    max_distance: float,
    min_face_confidence: float,
    min_face_size: int,
) -> tuple[int, list[dict]]:
    """Detect + match faces in a single image. SYNCHRONOUS / CPU-heavy.

    Reuses ``FaceRecognizer.recognize_image`` -- the same call the image/gallery
    identify paths use. Returns ``(faces_detected, persons)`` where ``persons``
    is the deduplicated performer list.
    """
    results = recognizer.recognize_image(
        image,
        top_k=top_k,
        max_distance=max_distance,
        min_face_confidence=min_face_confidence,
        min_face_size=min_face_size,
    )

    faces_detected = len(results)

    pairs = []
    for result in results:
        if result.matches:
            best = result.matches[0]
            pairs.append((
                best.stashdb_id,
                best.name,
                _clamp_confidence(getattr(best, "combined_score", None)),
            ))

    return faces_detected, _person_dicts_from_matches(pairs)


def run_video_pipeline(
    recognizer,
    frames,
    *,
    top_k: int,
    max_distance: float,
    min_face_confidence: float,
    min_face_size: int,
    cluster_threshold: float,
) -> tuple[int, list[dict]]:
    """Detect + cluster + match faces across sampled video frames.

    SYNCHRONOUS / CPU-heavy. Mirrors the frequency-matching pipeline of
    ``identify_scene`` (Phase 1 detect -> Phase 2 batch-embed -> Phase 3 match ->
    clustered frequency matching) without any Stash / fingerprint side effects.

    Returns ``(faces_detected, persons)``.
    """
    import face_config
    from matching import MatchingConfig
    from recognizer import RecognitionResult
    from scene_matcher import clustered_frequency_matching

    # Phase 1: detect all faces across all frames
    detected_faces = []  # (frame_index, DetectedFace)
    total_faces = 0
    for frame in frames:
        faces = recognizer.generator.detect_faces(
            frame.image,
            min_confidence=min_face_confidence,
        )
        for face in faces:
            total_faces += 1
            if face.bbox["w"] >= min_face_size and face.bbox["h"] >= min_face_size:
                detected_faces.append((frame.frame_index, face))

    if not detected_faces:
        return total_faces, []

    # Phase 2: batch-embed every kept face (2 model calls total)
    embeddings = recognizer.generator.get_embeddings_batch(
        [face.image for _, face in detected_faces]
    )

    # Phase 3: match each face against the index using precomputed embeddings
    match_config = MatchingConfig(
        query_k=100,
        facenet_weight=face_config.FACENET_WEIGHT,
        arcface_weight=face_config.ARCFACE_WEIGHT,
        max_results=top_k * 2,
        max_distance=max_distance,
    )

    all_results = []
    for (frame_idx, face), embedding in zip(detected_faces, embeddings):
        matches, _match_result, _ = recognizer.recognize_face_v2(
            face, match_config, embedding=embedding
        )
        all_results.append(
            (frame_idx, RecognitionResult(face=face, matches=matches, embedding=embedding))
        )

    # Cluster faces into distinct persons, then identify each via frequency.
    persons = clustered_frequency_matching(
        all_results,
        recognizer,
        cluster_threshold=cluster_threshold,
        top_k=top_k,
        max_distance=max_distance,
    )

    pairs = []
    for person in persons:
        best = getattr(person, "best_match", None)
        if best is not None:
            # best is a PerformerMatchResponse (confidence already in [0,1]).
            pairs.append((best.stashdb_id, best.name, best.confidence))

    return total_faces, _person_dicts_from_matches(pairs)

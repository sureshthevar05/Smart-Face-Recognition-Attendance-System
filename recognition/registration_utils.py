import json
import os
import shutil
import threading
import uuid
import cv2
import numpy as np
from django.conf import settings
from django.core.signing import BadSignature, SignatureExpired, TimestampSigner
from django.db.models import Count, Max

from ai_engine import ImageProcessor
from .ai_models import GLOBAL_DETECTOR, GLOBAL_EMBEDDER
from .image_utils import extract_bbox, load_image_from_upload, resize_image_max_dim
from .models import FaceEmbedding, StudentRegistration

TOKEN_SIGNER = TimestampSigner(salt='hsfas-student-registration')
REQUIRED_POSES = ('front', 'left', 'right')
POSE_LABELS = {
    'front': 'Front',
    'left': 'Slight Left',
    'right': 'Slight Right',
}
POSE_FILENAMES = {
    'front': 'img1.jpg',
    'left': 'img2.jpg',
    'right': 'img3.jpg',
}


def sanitize_path_segment(value: str) -> str:
    """Keep only alphanumeric, underscore, or hyphen characters for safe folder paths."""
    cleaned = "".join(c for c in str(value).strip() if c.isalnum() or c in ('_', '-'))
    return cleaned or "unknown"


def issue_registration_token(email: str) -> str:
    """Create a signed temporary registration token bound to a verified email."""
    return TOKEN_SIGNER.sign(email.strip().lower())


def verify_registration_token(token: str, max_age: int = 3600):
    """Verify a signed registration token and return the normalized email or None."""
    if not token:
        return None
    try:
        return TOKEN_SIGNER.unsign(token.strip(), max_age=max_age)
    except (BadSignature, SignatureExpired):
        return None


def resolve_registration_email_from_token(token: str):
    """
    Resolve either an OTP-verified registration token OR an active rejection
    resubmission UUID token into (email, active_rejected_registration_or_None).
    """
    if not token:
        return None, None

    email = verify_registration_token(token)
    if email:
        return email, None

    try:
        parsed_uuid = uuid.UUID(str(token).strip())
    except ValueError:
        return None, None

    reg = StudentRegistration.objects.filter(
        resubmit_token=parsed_uuid,
        status='REJECTED',
        resubmit_token_used=False,
    ).first()
    if reg:
        return reg.email, reg
    return None, None


def extract_embedding_vector(sdk_emb):
    """Normalize an SDK embedding object into a unit-norm 1D float32 numpy array."""
    if hasattr(sdk_emb, 'embedding') and hasattr(sdk_emb.embedding, 'values'):
        vec = np.asarray(sdk_emb.embedding.values, dtype=np.float32)
    elif hasattr(sdk_emb, 'values'):
        vec = np.asarray(sdk_emb.values, dtype=np.float32)
    else:
        vec = np.asarray(sdk_emb, dtype=np.float32)

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D embedding vectors."""
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b)) + 1e-10
    return float(np.dot(vec_a, vec_b) / denom)


class _EmbeddingMatrixCache:
    """
    Thread-safe in-memory cache of unit-norm FaceEmbedding matrices grouped by vector dimension.
    Auto-invalidates via a lightweight aggregate fingerprint (count, max id, max created_at)
    so checking an uploaded photo against 3,000+ enrolled students takes < 1 ms.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._fingerprint = None
        self._buckets = {}  # dim -> (matrix_f32, emails_tuple, rolls_tuple)

    def _current_fingerprint(self):
        agg = FaceEmbedding.objects.aggregate(
            cnt=Count('embedding_id'),
            max_id=Max('embedding_id'),
            max_ts=Max('created_at'),
        )
        return (agg['cnt'] or 0, agg['max_id'] or 0, agg['max_ts'])

    def _rebuild(self):
        grouped = {}
        rows = FaceEmbedding.objects.select_related('student').values_list(
            'embedding_vector', 'student__email', 'student__roll_number'
        )
        for raw_vec, email, roll in rows:
            try:
                vec = np.asarray(json.loads(raw_vec), dtype=np.float32)
                if vec.ndim != 1 or vec.size == 0:
                    continue
                norm = float(np.linalg.norm(vec))
                if norm <= 0:
                    continue
                vec = vec / norm
                dim = int(vec.shape[0])
                grouped.setdefault(dim, ([], [], []))
                grouped[dim][0].append(vec)
                grouped[dim][1].append(str(email or '').strip().lower())
                grouped[dim][2].append(str(roll or '').strip())
            except Exception:
                continue

        built = {}
        for dim, (vecs, emails, rolls) in grouped.items():
            built[dim] = (np.stack(vecs).astype(np.float32), tuple(emails), tuple(rolls))
        return built

    def get_matrix(self, dim: int):
        fp = self._current_fingerprint()
        with self._lock:
            if self._fingerprint != fp:
                self._buckets = self._rebuild()
                self._fingerprint = fp
            return self._buckets.get(dim)


_EMBEDDING_CACHE = _EmbeddingMatrixCache()


def find_duplicate_registered_face(embedding_vec: np.ndarray, exclude_email: str = None):
    """
    Compare a normalized face embedding against all enrolled FaceEmbedding rows.
    Returns {'matched': True, 'similarity': float, 'roll_number': str, 'email': str}
    or {'matched': False}.
    """
    if embedding_vec is None or embedding_vec.ndim != 1 or embedding_vec.size == 0:
        return {'matched': False}

    norm = float(np.linalg.norm(embedding_vec))
    if norm <= 0:
        return {'matched': False}
    query_vec = (embedding_vec / norm).astype(np.float32)

    entry = _EMBEDDING_CACHE.get_matrix(int(query_vec.shape[0]))
    if not entry:
        return {'matched': False}

    matrix, emails, rolls = entry
    sims = matrix @ query_vec

    excluded = str(exclude_email or '').strip().lower()
    if excluded:
        mask = np.array([e != excluded for e in emails], dtype=bool)
        if not np.any(mask):
            return {'matched': False}
        filtered_sims = np.where(mask, sims, -1.0)
    else:
        filtered_sims = sims

    best_idx = int(np.argmax(filtered_sims))
    best_sim = float(filtered_sims[best_idx])
    threshold = getattr(settings, 'DUPLICATE_FACE_SIMILARITY_THRESHOLD', 0.70)

    if best_sim >= threshold:
        return {
            'matched': True,
            'similarity': best_sim,
            'roll_number': rolls[best_idx],
            'email': emails[best_idx],
        }
    return {'matched': False}


def validate_and_prepare_photo(uploaded_file, pose: str, exclude_email: str = None):
    """
    Decode, EXIF-correct, resize, and validate a single student registration photo.
    Returns a dict with public ValidatePhotoResponse fields plus internal bgr_image/metrics/embedding.
    """
    issues = []
    face_count = 0
    face_width = 0
    face_size_ok = False
    sharpness_ok = False
    blur_score = 0.0
    bgr_image = None
    embedding_vec = None

    max_bytes = getattr(settings, 'MAX_REGISTRATION_IMAGE_BYTES', 10 * 1024 * 1024)
    file_size = getattr(uploaded_file, 'size', None)
    if file_size is not None and file_size > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        actual_mb = file_size / (1024 * 1024)
        return {
            'valid': False,
            'pose': pose,
            'faceCount': 0,
            'sharpnessOk': False,
            'faceSizeOk': False,
            'issues': ['INVALID_IMAGE'],
            'message': f'Image file is too large ({actual_mb:.1f} MB). Maximum allowed size is {max_mb:.0f} MB.',
            '_bgr_image': None,
            '_blur_score': 0.0,
            '_face_width': 0,
            '_embedding': None,
        }

    try:
        rgb_image = load_image_from_upload(uploaded_file)
    except Exception as exc:
        return {
            'valid': False,
            'pose': pose,
            'faceCount': 0,
            'sharpnessOk': False,
            'faceSizeOk': False,
            'issues': ['INVALID_IMAGE'],
            'message': f'Could not read image file: {exc}',
            '_bgr_image': None,
            '_blur_score': 0.0,
            '_face_width': 0,
            '_embedding': None,
        }

    max_dim = getattr(settings, 'REGISTRATION_IMAGE_MAX_DIM', 1280)
    rgb_image = resize_image_max_dim(rgb_image, max_dim=max_dim)
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    image_obj = ImageProcessor.load(bgr_image)
    detections, backend_faces = GLOBAL_DETECTOR.detect(image_obj)
    face_count = len(detections)

    min_face_px = getattr(settings, 'MIN_FACE_SIZE_PX', 112)
    min_blur = getattr(settings, 'MIN_BLUR_VARIANCE', 45.0)

    if face_count == 0:
        issues.append('NO_FACE')
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness_ok = blur_score >= min_blur
    elif face_count > 1:
        issues.append('MULTIPLE_FACES')
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness_ok = blur_score >= min_blur
    else:
        x1, y1, x2, y2 = extract_bbox(detections[0])
        h_img, w_img = gray.shape[:2]
        x1_c, y1_c = max(0, x1), max(0, y1)
        x2_c, y2_c = min(w_img, x2), min(h_img, y2)

        face_width = max(0, x2_c - x1_c)
        face_height = max(0, y2_c - y1_c)
        face_size_ok = min(face_width, face_height) >= min_face_px
        if not face_size_ok:
            issues.append('FACE_TOO_SMALL')

        face_roi = gray[y1_c:y2_c, x1_c:x2_c] if (x2_c > x1_c and y2_c > y1_c) else gray
        blur_score = float(cv2.Laplacian(face_roi, cv2.CV_64F).var())
        sharpness_ok = blur_score >= min_blur
        if not sharpness_ok:
            issues.append('BLURRY')

        sdk_embeddings = GLOBAL_EMBEDDER.embed(detections, backend_faces)
        if sdk_embeddings:
            embedding_vec = extract_embedding_vector(sdk_embeddings[0])
            if not issues:
                dup = find_duplicate_registered_face(embedding_vec, exclude_email=exclude_email)
                if dup.get('matched'):
                    issues.append('DUPLICATE_FACE')
                    print(
                        f"[DUPLICATE FACE BLOCKED] uploader={exclude_email or 'unknown'} "
                        f"pose={pose} matched_roll={dup.get('roll_number')} sim={dup.get('similarity'):.4f}"
                    )
        else:
            issues.append('NO_FACE')

    if not issues:
        message = 'Photo passed quality checks.'
    elif 'DUPLICATE_FACE' in issues:
        message = (
            'This photo matches an already registered student profile. '
            'Please upload your own photos only (or contact your CSE coordinator if you are an identical twin).'
        )
    elif 'NO_FACE' in issues:
        message = 'No clear face was detected. Please face the camera in bright lighting.'
    elif 'MULTIPLE_FACES' in issues:
        message = f'{face_count} faces detected. Only you should appear in the photo.'
    elif 'FACE_TOO_SMALL' in issues and 'BLURRY' in issues:
        message = 'Your face is too small and blurry. Move closer and hold steady.'
    elif 'FACE_TOO_SMALL' in issues:
        message = 'Your face is too far away. Move closer to the camera inside the guide.'
    elif 'BLURRY' in issues:
        message = 'Photo is too blurry. Clean your lens, hold steady, and use brighter lighting.'
    else:
        message = 'Photo failed quality checks. Please retake.'

    return {
        'valid': len(issues) == 0,
        'pose': pose,
        'faceCount': face_count,
        'sharpnessOk': sharpness_ok,
        'faceSizeOk': face_size_ok,
        'issues': issues,
        'message': message,
        '_bgr_image': bgr_image,
        '_blur_score': round(blur_score, 2),
        '_face_width': int(face_width),
        '_embedding': embedding_vec,
    }


def check_cross_photo_consistency(files_by_pose: dict, exclude_email: str = None):
    """
    Validate all 3 pose files individually and verify they depict the same person.
    Returns (consistency_response_dict, prepared_results_by_pose).
    """
    prepared = {}
    invalid_poses = []
    duplicate_poses = []
    for pose in REQUIRED_POSES:
        res = validate_and_prepare_photo(files_by_pose[pose], pose, exclude_email=exclude_email)
        prepared[pose] = res
        if not res['valid'] or res['_embedding'] is None:
            invalid_poses.append(pose)
        if 'DUPLICATE_FACE' in res.get('issues', []):
            duplicate_poses.append(pose)

    if duplicate_poses:
        return {
            'consistent': False,
            'mismatchedPoses': duplicate_poses,
            'message': (
                'One or more photos match an already registered student profile. '
                'Please upload your own photos only (or contact your CSE coordinator if you are an identical twin).'
            ),
        }, prepared

    if invalid_poses:
        return {
            'consistent': False,
            'mismatchedPoses': invalid_poses,
            'message': 'Please fix quality issues in the highlighted pose(s) before checking identity consistency.',
        }, prepared

    front_emb = prepared['front']['_embedding']
    left_emb = prepared['left']['_embedding']
    right_emb = prepared['right']['_embedding']

    min_sim = getattr(settings, 'CROSS_PHOTO_MIN_SIMILARITY', 0.45)
    sim_fl = cosine_similarity(front_emb, left_emb)
    sim_fr = cosine_similarity(front_emb, right_emb)
    sim_lr = cosine_similarity(left_emb, right_emb)

    prepared['front']['_similarity'] = 1.0
    prepared['left']['_similarity'] = round(sim_fl, 4)
    prepared['right']['_similarity'] = round(sim_fr, 4)

    mismatched = []
    if sim_fl < min_sim and sim_fr < min_sim and sim_lr >= min_sim:
        mismatched = ['front']
    else:
        if sim_fl < min_sim:
            mismatched.append('left')
        if sim_fr < min_sim:
            mismatched.append('right')

    if mismatched:
        labels = ', '.join(POSE_LABELS[p] for p in mismatched)
        return {
            'consistent': False,
            'mismatchedPoses': mismatched,
            'message': f'Photos appear to show different people ({labels} did not match Front). Please ensure all 3 photos are of you.',
        }, prepared

    return {
        'consistent': True,
        'mismatchedPoses': [],
        'message': 'All three photos passed quality checks and match the same person.',
    }, prepared


def save_pending_registration_images(roll_number: str, year: str, section: str, prepared_by_pose: dict):
    """
    Write JPEG-compressed pending registration photos to:
      media/registrations/pending/<year>/<section>/<roll_number>/img1..3.jpg
    Returns a dict of pose -> relative path (from BASE_DIR, forward slashes).
    """
    clean_year = sanitize_path_segment(year)
    clean_sec = sanitize_path_segment(section)
    clean_roll = sanitize_path_segment(roll_number)

    pending_dir = os.path.join(
        str(settings.MEDIA_ROOT),
        'registrations',
        'pending',
        clean_year,
        clean_sec,
        clean_roll,
    )
    os.makedirs(pending_dir, exist_ok=True)

    quality = getattr(settings, 'REGISTRATION_JPEG_QUALITY', 85)
    saved_paths = {}

    for pose in REQUIRED_POSES:
        bgr_img = prepared_by_pose[pose]['_bgr_image']
        filename = POSE_FILENAMES[pose]
        abs_path = os.path.join(pending_dir, filename)
        cv2.imwrite(abs_path, bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        rel_path = os.path.relpath(abs_path, str(settings.BASE_DIR)).replace('\\', '/')
        saved_paths[pose] = rel_path

    return saved_paths


def promote_registration_to_gallery(registration: StudentRegistration):
    """
    Move approved registration images from pending/ into the production gallery folder:
      gallery/<department> <year> <section>/<roll_number>/img1..3.jpg
    Updates RegistrationImage.file_path in-place and cleans up empty pending dir.
    """
    class_folder = f"{registration.department} {registration.year} {registration.section}"
    gallery_dir = os.path.join(
        str(settings.BASE_DIR),
        'gallery',
        class_folder,
        sanitize_path_segment(registration.roll_number),
    )
    os.makedirs(gallery_dir, exist_ok=True)

    old_dirs = set()
    for reg_img in registration.images.all():
        src_abs = os.path.join(str(settings.BASE_DIR), reg_img.file_path)
        filename = POSE_FILENAMES.get(reg_img.pose_label, os.path.basename(src_abs))
        dst_abs = os.path.join(gallery_dir, filename)

        if os.path.exists(src_abs) and os.path.abspath(src_abs) != os.path.abspath(dst_abs):
            old_dirs.add(os.path.dirname(src_abs))
            shutil.move(src_abs, dst_abs)

        reg_img.file_path = os.path.relpath(dst_abs, str(settings.BASE_DIR)).replace('\\', '/')
        reg_img.save(update_fields=['file_path'])

    for old_dir in old_dirs:
        try:
            if os.path.isdir(old_dir) and not os.listdir(old_dir):
                os.rmdir(old_dir)
        except OSError:
            pass

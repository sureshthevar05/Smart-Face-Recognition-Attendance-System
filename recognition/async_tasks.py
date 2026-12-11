import os
import time
import json
import uuid
import cv2
import numpy as np
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from django.conf import settings
from django.db import connection
from django.utils import timezone

from .models import (
    AttendanceSession, Attendance, SessionImage,
    Student, FaceEmbedding, Timetable
)
from .image_utils import (
    extract_bbox,
    draw_detection,
    resize_image_max_dim,
    draw_image_watermark
)
from .ai_models import GLOBAL_DETECTOR, GLOBAL_EMBEDDER
from ai_engine import Matcher, ImageProcessor, AIEngineConfig
from ai_engine.schemas import PersonProfile, EmbeddingVector

# Bounded worker pool to prevent CPU thread thrashing and memory exhaustion
# Defaults to 2 concurrent heavy ML tasks (optimal for 4-8 core CPUs)
CONCURRENCY = getattr(settings, 'ATTENDANCE_WORKER_CONCURRENCY', 2)
WORKER_POOL = ThreadPoolExecutor(max_workers=CONCURRENCY, thread_name_prefix="hsfas_worker")


def process_attendance_pipeline(
    session_id: int,
    image_paths: list,
    timetable_slot_id: int,
    class_date_str: str,
    threshold: float = 0.45,
    debug_mode: bool = False,
    media_url_base: str = "/media/"
):
    """
    Executes the complete attendance recognition pipeline asynchronously.
    Runs inside a background worker thread.
    """
    start_time = time.perf_counter()
    now = timezone.now()

    try:
        session = AttendanceSession.objects.select_related('timetable_slot__course', 'timetable_slot__period').get(id=session_id)
        session.status = 'Processing'
        session.error_message = None
        session.save(update_fields=['status', 'error_message'])

        timetable_slot = session.timetable_slot
        department = timetable_slot.target_department
        year = timetable_slot.target_year
        section = timetable_slot.target_section

        # Fetch enrolled roster
        roster_students = list(
            Student.objects.filter(department=department, year=year, section=section)
        )
        if not roster_students:
            raise ValueError(f"No students found for department={department}, year={year}, section={section}")

        # Fetch enrolled embeddings in 1 single DB query
        embeddings = FaceEmbedding.objects.select_related('student').filter(
            student__department=department,
            student__year=year,
            student__section=section,
        )

        gallery = []
        python_gallery = []
        student_lookup = {}
        for e in embeddings:
            try:
                vec = np.array(json.loads(e.embedding_vector), dtype=float)
                student_id_str = str(e.student.student_id)
                student_lookup[student_id_str] = e.student
                python_gallery.append({'person_id': student_id_str, 'vec': vec})
                gallery.append(
                    PersonProfile(
                        person_id=student_id_str,
                        display_name=e.student.full_name,
                        embedding=EmbeddingVector(values=vec)
                    )
                )
            except Exception:
                continue

        output_dir = os.path.join(settings.MEDIA_ROOT, "attendance_results")
        os.makedirs(output_dir, exist_ok=True)

        matcher = Matcher(AIEngineConfig(similarity_threshold=threshold))

        all_present_students = {}
        unknown_count = 0
        annotated_image_urls = []
        pending_review = []
        count = 1

        date_filename_str = now.strftime("%Y%m%d_%H%M%S")
        clean_dept = "".join(c for c in str(department) if c.isalnum())
        clean_year = "".join(c for c in str(year) if c.isalnum())
        clean_sec = "".join(c for c in str(section) if c.isalnum())

        for img_path in image_paths:
            if not os.path.exists(img_path):
                continue

            bgr_image = cv2.imread(img_path)
            if bgr_image is None:
                continue

            bgr_image = resize_image_max_dim(bgr_image, max_dim=1920)
            clean_image = bgr_image.copy()
            image = ImageProcessor.load(bgr_image)

            detections, backend_faces = GLOBAL_DETECTOR.detect(image)
            sdk_embeddings = GLOBAL_EMBEDDER.embed(detections, backend_faces)

            for sdk_emb, det in zip(sdk_embeddings, detections):
                try:
                    res = matcher.match(sdk_emb, gallery)
                except Exception:
                    continue

                matched = res.matched
                best_score = float(res.similarity)
                best_student = None

                if res.person:
                    best_student = student_lookup.get(str(res.person.person_id))

                # Fallback cosine matching if needed
                if best_student is None and len(python_gallery) > 0:
                    try:
                        if hasattr(sdk_emb, 'embedding') and hasattr(sdk_emb.embedding, 'values'):
                            emb_vec = np.array(sdk_emb.embedding.values)
                        elif hasattr(sdk_emb, 'values'):
                            emb_vec = np.array(sdk_emb.values)
                        elif isinstance(sdk_emb, (list, np.ndarray)):
                            emb_vec = np.array(sdk_emb)
                        else:
                            emb_vec = None

                        if emb_vec is not None:
                            max_sim = -1.0
                            best_p_id = None
                            for p in python_gallery:
                                p_vec = p['vec']
                                sim = np.dot(emb_vec, p_vec) / (np.linalg.norm(emb_vec) * np.linalg.norm(p_vec) + 1e-10)
                                if sim > max_sim:
                                    max_sim = sim
                                    best_p_id = p['person_id']
                            if best_p_id:
                                best_student = student_lookup.get(best_p_id)
                                best_score = float(max_sim)
                    except Exception:
                        pass

                if matched and best_student:
                    label = f"{best_student.full_name} {best_score:.2f}"
                else:
                    label = f"Unknown {best_score:.2f}"
                    unknown_count += 1

                try:
                    bbox = extract_bbox(det)
                except Exception:
                    bbox = None

                if bbox:
                    draw_detection(bgr_image, bbox, label, matched)

                    # Intercept high-confidence unknowns for pending review
                    if not matched and best_student and best_score >= 0.3:
                        x1, y1, x2, y2 = bbox
                        h, w = bgr_image.shape[:2]
                        expand_w, expand_h = int((x2 - x1) * 0.3), int((y2 - y1) * 0.3)
                        nx1, ny1 = max(0, x1 - expand_w), max(0, y1 - expand_h)
                        nx2, ny2 = min(w, x2 + expand_w), min(h, y2 + expand_h)

                        if nx2 > nx1 and ny2 > ny1:
                            face_crop = clean_image[ny1:ny2, nx1:nx2]
                            crop_filename = f"{clean_dept}_{clean_year}_{clean_sec}_crop_{uuid.uuid4().hex[:8]}.jpg"
                            crop_filepath = os.path.join(output_dir, crop_filename)
                            cv2.imwrite(crop_filepath, face_crop)

                            pending_review.append({
                                'id': str(uuid.uuid4()),
                                'student_id': best_student.student_id,
                                'display_name': best_student.full_name,
                                'similarity': round(best_score * 100, 1),
                                'image_url': f"{media_url_base}attendance_results/{crop_filename}"
                            })

                if matched and best_student:
                    student_id = str(best_student.student_id)
                    if (
                        student_id not in all_present_students
                        or best_score > all_present_students[student_id]['similarity']
                    ):
                        all_present_students[student_id] = {
                            'similarity': best_score,
                            'student': best_student,
                        }

            timestamp_watermark_str = now.strftime("%Y-%m-%d %H:%M:%S")
            draw_image_watermark(bgr_image, department, year, section, timestamp_watermark_str)

            filename = f"{clean_dept}_{clean_year}_{clean_sec}_{date_filename_str}_{count}.jpg"
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, bgr_image)
            annotated_image_urls.append(f"{media_url_base}attendance_results/{filename}")
            count += 1

        # Filter pending review to remove students present in other images
        final_pending_review = []
        for pr in pending_review:
            if str(pr['student_id']) not in all_present_students:
                final_pending_review.append(pr)
            else:
                try:
                    fname = pr['image_url'].split('/')[-1]
                    fpath = os.path.join(output_dir, fname)
                    if os.path.exists(fpath):
                        os.remove(fpath)
                except Exception:
                    pass

        total_students = len(roster_students)
        present_count = len(all_present_students)
        absent_count = total_students - present_count

        # Save annotated image records
        SessionImage.objects.filter(session=session).delete()
        for img_url in annotated_image_urls:
            SessionImage.objects.create(session=session, image_url=img_url)

        # Re-save attendance rows
        Attendance.objects.filter(session=session).delete()
        attendance_bulk = []
        for student in roster_students:
            student_id_str = str(student.student_id)
            match = all_present_students.get(student_id_str)
            is_present = match is not None
            similarity = round(float(match['similarity']), 4) if is_present else None

            attendance_bulk.append(
                Attendance(
                    session=session,
                    student=student,
                    present=is_present,
                    similarity=similarity
                )
            )
        Attendance.objects.bulk_create(attendance_bulk)

        elapsed_seconds = round(time.perf_counter() - start_time, 2)

        # Update Session with completed status and serialized review data
        session.status = 'Completed'
        session.total_students = total_students
        session.present_count = present_count
        session.absent_count = absent_count
        session.unknown_count = unknown_count
        session.processing_time_seconds = elapsed_seconds
        session.pending_review_data = json.dumps(final_pending_review)
        session.save()

    except Exception as ex:
        try:
            session = AttendanceSession.objects.get(id=session_id)
            session.status = 'Failed'
            session.error_message = str(ex)
            session.save(update_fields=['status', 'error_message'])
        except Exception:
            pass
    finally:
        # Close connection for this thread to prevent SQLite/Postgres leaks
        connection.close()


def enqueue_attendance_job(
    session_id: int,
    image_paths: list,
    timetable_slot_id: int,
    class_date_str: str,
    threshold: float = 0.45,
    debug_mode: bool = False,
    media_url_base: str = "/media/"
):
    """
    Dispatches the attendance processing job to the background worker pool.
    Returns the Future object immediately without blocking.
    """
    return WORKER_POOL.submit(
        process_attendance_pipeline,
        session_id=session_id,
        image_paths=image_paths,
        timetable_slot_id=timetable_slot_id,
        class_date_str=class_date_str,
        threshold=threshold,
        debug_mode=debug_mode,
        media_url_base=media_url_base
    )


def _check_duplicate_face(student, new_vec: np.ndarray):
    """Warn reviewers if a newly embedded face closely matches another student in the same class."""
    from .registration_utils import cosine_similarity

    threshold = getattr(settings, "DUPLICATE_FACE_SIMILARITY_THRESHOLD", 0.70)
    peers = (
        FaceEmbedding.objects.select_related("student")
        .filter(
            student__department=student.department,
            student__year=student.year,
            student__section=student.section,
        )
        .exclude(student=student)
    )
    best_sim = -1.0
    best_peer = None
    for fe in peers:
        try:
            peer_vec = np.asarray(json.loads(fe.embedding_vector), dtype=np.float32)
            sim = cosine_similarity(new_vec, peer_vec)
            if sim > best_sim:
                best_sim = sim
                best_peer = fe.student
        except Exception:
            continue

    if best_peer and best_sim >= threshold:
        return (
            f"High similarity ({best_sim:.2f}) with existing student "
            f"{best_peer.roll_number} ({best_peer.full_name})."
        )
    return None


def _resolve_registration_image_paths(student, reg):
    paths = []
    if reg:
        for img in reg.images.all():
            abs_path = os.path.join(str(settings.BASE_DIR), img.file_path)
            if os.path.isfile(abs_path):
                paths.append(abs_path)

    if not paths:
        gallery_dir = os.path.join(
            str(settings.BASE_DIR),
            "gallery",
            f"{student.department} {student.year} {student.section}",
            student.roll_number,
        )
        if os.path.isdir(gallery_dir):
            for fname in sorted(os.listdir(gallery_dir)):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    paths.append(os.path.join(gallery_dir, fname))
    return paths


def claim_next_embedding_job():
    """Atomically claim the oldest PENDING FaceEmbeddingQueue job."""
    from django.db import transaction
    from .models import FaceEmbeddingQueue

    with transaction.atomic():
        qs = (
            FaceEmbeddingQueue.objects.select_related("student", "registration")
            .filter(status="PENDING")
            .order_by("created_at")
        )
        if connection.features.has_select_for_update_skip_locked:
            qs = qs.select_for_update(skip_locked=True)
        elif connection.features.has_select_for_update:
            qs = qs.select_for_update()

        job = qs.first()
        if not job:
            return None

        job.status = "PROCESSING"
        job.attempts += 1
        job.error_message = None
        job.save(update_fields=["status", "attempts", "error_message", "updated_at"])
        return job


def process_embedding_queue_job(job_id: int):
    """
    Generate normalized ArcFace FaceEmbedding for an approved FaceEmbeddingQueue job.
    Safe to run inside WORKER_POOL or from the standalone run_embedding_worker command.
    """
    import traceback
    from django.db import transaction
    from .models import FaceEmbeddingQueue
    from .registration_utils import extract_embedding_vector

    try:
        job = FaceEmbeddingQueue.objects.select_related("student", "registration").get(id=job_id)
        if job.status == "PENDING":
            job.status = "PROCESSING"
            job.attempts += 1
            job.error_message = None
            job.save(update_fields=["status", "attempts", "error_message", "updated_at"])
        elif job.status == "COMPLETED":
            return True, None

        student = job.student
        reg = job.registration
        image_paths = _resolve_registration_image_paths(student, reg)
        if not image_paths:
            raise ValueError(f"No approved images found for {student.roll_number}.")

        vectors = []
        max_dim = getattr(settings, "REGISTRATION_IMAGE_MAX_DIM", 1280)
        for abs_path in image_paths:
            bgr_image = cv2.imread(abs_path)
            if bgr_image is None:
                raise ValueError(f"Could not read image at {abs_path}")

            bgr_image = resize_image_max_dim(bgr_image, max_dim=max_dim)
            image_obj = ImageProcessor.load(bgr_image)
            detections, backend_faces = GLOBAL_DETECTOR.detect(image_obj)
            if len(detections) != 1:
                raise ValueError(
                    f"Expected 1 face in {os.path.basename(abs_path)}, found {len(detections)}"
                )

            sdk_embeddings = GLOBAL_EMBEDDER.embed(detections, backend_faces)
            if not sdk_embeddings:
                raise ValueError(f"Embedding failed for {os.path.basename(abs_path)}")

            vectors.append(extract_embedding_vector(sdk_embeddings[0]))

        stacked = np.stack(vectors)
        mean_vec = np.mean(stacked, axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 0:
            mean_vec = mean_vec / norm

        dup_warning = _check_duplicate_face(student, mean_vec)

        with transaction.atomic():
            FaceEmbedding.objects.filter(student=student).delete()
            FaceEmbedding.objects.create(
                student=student,
                embedding_vector=json.dumps(mean_vec.tolist()),
            )

            job.status = "COMPLETED"
            job.error_message = None
            job.save(update_fields=["status", "error_message", "updated_at"])

            if reg:
                reg.status = "EMBEDDED"
                if dup_warning:
                    reg.duplicate_face_warning = dup_warning
                reg.save(update_fields=["status", "duplicate_face_warning", "updated_at"])

        return True, dup_warning

    except Exception as exc:
        err_msg = f"{exc}\n{traceback.format_exc()}"
        try:
            job = FaceEmbeddingQueue.objects.select_related("registration").get(id=job_id)
            job.status = "FAILED"
            job.error_message = err_msg
            job.save(update_fields=["status", "error_message", "updated_at"])
            if job.registration:
                job.registration.status = "FAILED"
                job.registration.save(update_fields=["status", "updated_at"])
        except Exception:
            pass
        return False, str(exc)
    finally:
        connection.close()


def enqueue_embedding_job(job_id: int):
    """Submit a queued FaceEmbeddingQueue job to the in-process worker pool."""
    return WORKER_POOL.submit(process_embedding_queue_job, job_id=job_id)

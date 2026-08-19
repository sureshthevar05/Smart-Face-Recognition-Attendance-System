import os
import multiprocessing
import onnxruntime as ort

# Unlock all CPU cores for C++ ONNX Runtime and BLAS matrix multiplication
cpu_count_int = multiprocessing.cpu_count()
cpu_count_str = str(cpu_count_int)
os.environ["OMP_NUM_THREADS"] = cpu_count_str
os.environ["MKL_NUM_THREADS"] = cpu_count_str
os.environ["OPENBLAS_NUM_THREADS"] = cpu_count_str
os.environ["NUMEXPR_NUM_THREADS"] = cpu_count_str

# Enable ONNX C++ Graph Optimization Level (ORT_ENABLE_ALL) & Parallel Execution
try:
    default_so = ort.SessionOptions()
    default_so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    default_so.execution_mode = ort.ExecutionMode.ORT_PARALLEL
    default_so.intra_op_num_threads = cpu_count_int
    default_so.inter_op_num_threads = cpu_count_int
except Exception:
    pass

from django.shortcuts import render, redirect
from django.http import HttpResponse
from django.views.decorators.csrf import csrf_exempt
from .models import FaceEmbeddingQueue, Student, FaceEmbedding, Attendance

# DRF imports
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.response import Response
from rest_framework import status

import json
import time
from django.utils import timezone
from django.conf import settings

import uuid
import cv2
import numpy as np

# Supporting helper functions
from .services import load_image_from_upload, extract_bbox, draw_detection, resize_image_max_dim, draw_image_watermark

# Direct Native SDK Core & Schemas (thread-safe, high-speed C++ matching)
from ai_engine import Detector, Embedder, Matcher, ImageProcessor, AIEngineConfig
from ai_engine.schemas import PersonProfile, EmbeddingVector

# Load AI models ONCE at Django startup for maximum CPU performance & speed
DETECTOR_CONFIG = AIEngineConfig(detector_size=(480, 480))
GLOBAL_DETECTOR = Detector(config=DETECTOR_CONFIG)
GLOBAL_EMBEDDER = Embedder()


def index(request):
    """Serve frontend.html directly at the root URL."""
    html_path = os.path.join(settings.BASE_DIR, "frontend", "frontend.html")
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return HttpResponse(f.read(), content_type="text/html")
    except Exception as ex:
        return HttpResponse(f"Error loading frontend.html: {ex}", status=500)


def resize_image_max_dim(image_array, max_dim=1920):
    """Downscale image if width or height exceeds max_dim while preserving aspect ratio."""
    height, width = image_array.shape[:2]
    if max(height, width) > max_dim:
        scale = max_dim / float(max(height, width))
        new_width = int(width * scale)
        new_height = int(height * scale)
        return cv2.resize(image_array, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return image_array


def draw_image_watermark(image, department, year, section, timestamp_str):
    """Draw class details, department, section, and date/time on the bottom-right corner of the image."""
    h, w = image.shape[:2]

    line1 = f"Dept: {department} | Year: {year} | Sec: {section}"
    line2 = f"Date: {timestamp_str}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(w, h) / 1600.0)
    thickness = max(1, int(font_scale * 2))

    (w1, h1), _ = cv2.getTextSize(line1, font, font_scale, thickness)
    (w2, h2), _ = cv2.getTextSize(line2, font, font_scale, thickness)

    max_text_width = max(w1, w2)
    total_height = h1 + h2 + 12

    margin_x = 15
    margin_y = 15

    box_x1 = max(0, w - max_text_width - (margin_x * 2))
    box_y1 = max(0, h - total_height - (margin_y * 2))
    box_x2 = min(w, w - 5)
    box_y2 = min(h, h - 5)

    # Semi-transparent dark background box for maximum legibility
    sub_img = image[box_y1:box_y2, box_x1:box_x2]
    if sub_img.size > 0:
        black_rect = np.zeros(sub_img.shape, dtype=np.uint8)
        res = cv2.addWeighted(sub_img, 0.4, black_rect, 0.6, 0)
        image[box_y1:box_y2, box_x1:box_x2] = res

    text1_x = max(10, w - margin_x - w1)
    text1_y = max(20, h - margin_y - h2 - 8)
    text2_x = max(10, w - margin_x - w2)
    text2_y = max(35, h - margin_y)

    cv2.putText(image, line1, (text1_x, text1_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    cv2.putText(image, line2, (text2_x, text2_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return image


@api_view(['POST'])
@parser_classes([MultiPartParser, FormParser])
def api_enrollments(request):
    """Enroll a student by roll_number with 1-5 images. Stores embeddings in FaceEmbedding.

    Expected multipart form-data:
    - roll_number: student's roll number (string)
    - images: one or more image files (use same field name for multiple files)
    """
    roll_number = request.data.get('roll_number')
    if not roll_number:
        return Response({'error': 'roll_number is required'}, status=status.HTTP_400_BAD_REQUEST)

    try:
        student = Student.objects.get(roll_number=roll_number)
    except Student.DoesNotExist:
        return Response({'error': 'student not found'}, status=status.HTTP_404_NOT_FOUND)

    images = request.FILES.getlist('images')
    if not images:
        return Response({'error': 'At least one image is required (field name "images")'}, status=status.HTTP_400_BAD_REQUEST)
    if len(images) > 5:
        return Response({'error': 'Maximum 5 images allowed'}, status=status.HTTP_400_BAD_REQUEST)

    vectors = []
    for img in images:
        try:
            image_array = load_image_from_upload(img)
            # Pre-scale oversized camera photos to max 1920px (1080p) while preserving aspect ratio
            image_array = resize_image_max_dim(image_array, max_dim=1920)
            # Fix: Convert RGB to BGR for AI model accuracy
            bgr_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            image = ImageProcessor.load(bgr_image)
            detections, backend_faces = GLOBAL_DETECTOR.detect(image)

            # Fix: Enforce exactly 1 face for individual student enrollment
            if len(detections) != 1:
                return Response(
                    {'error': f'Exactly one face must be present for enrollment, found {len(detections)}.'},
                    status=status.HTTP_400_BAD_REQUEST
                )

            sdk_embeddings = GLOBAL_EMBEDDER.embed(detections, backend_faces)
            vectors.append(sdk_embeddings[0].embedding.values)
        except Exception as ex:
            return Response({'error': 'processing failed for an image', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    if not vectors:
        return Response({'error': 'no valid face embeddings were generated'}, status=status.HTTP_400_BAD_REQUEST)

    try:
        stacked = np.stack(vectors)
        mean_vec = np.mean(stacked, axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm > 0:
            mean_vec = mean_vec / norm
        vec_list = mean_vec.tolist()
    except Exception as ex:
        return Response({'error': 'failed to aggregate embeddings', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    # Replace previous embeddings for this student with a single aggregated profile
    FaceEmbedding.objects.filter(student=student).delete()
    fe = FaceEmbedding.objects.create(student=student, embedding_vector=json.dumps(vec_list))

    return Response(
        {'created': [{'id': fe.embedding_id, 'student_id': student.student_id, 'embedding_count': len(vectors)}]},
        status=status.HTTP_201_CREATED
    )


@csrf_exempt
@api_view(['POST'])
def api_attendance(request):
    """Compute attendance from one or more classroom photos.

    Expected multipart form-data:
    - images: one or more classroom photo files
    - threshold: optional float similarity threshold (default 0.5)
    - debug: optional flag ('1'/'true'/'yes') to include diagnostics in the response
    - department, year, section: required, scope the roster + gallery

    Returns the full attendance session: summary stats (including an unknown-
    face count and processing time), the complete student roster with present/absent status,
    annotated classroom images, and a per-call timing breakdown for every
    ai_engine (Detector.detect / Embedder.embed / Matcher.match) invocation.
    """
    start_time = time.perf_counter()
    now = timezone.now()

    image_files = request.FILES.getlist('images')

    if not image_files:
        return Response(
            {'error': 'images are required (field name "images")'},
            status=status.HTTP_400_BAD_REQUEST
        )

    if len(image_files) > 5:
        return Response(
            {'error': 'Maximum 5 images allowed'},
            status=status.HTTP_400_BAD_REQUEST
        )

    try:
        threshold = float(request.data.get('threshold', 0.5))
    except Exception:
        threshold = 0.5

    debug_mode = str(request.data.get('debug', '')).lower() in ('1', 'true', 'yes')
    diagnostics = {'num_detections': 0, 'faces': []} if debug_mode else None

    department = request.data.get('department')
    year = request.data.get('year')
    section = request.data.get('section')

    if not department or not year or not section:
        return Response(
            {'error': 'department, year and section are required'},
            status=status.HTTP_400_BAD_REQUEST
        )

    # Roster for department/year/section
    roster_students = list(
        Student.objects.filter(department=department, year=year, section=section)
    )

    if not roster_students:
        return Response(
            {'error': 'no students found for the given department/year/section'},
            status=status.HTTP_400_BAD_REQUEST
        )

    # Build gallery in 1 SINGLE database query scoped to department/year/section
    embeddings = FaceEmbedding.objects.select_related('student').filter(
        student__department=department,
        student__year=year,
        student__section=section,
    )

    gallery = []
    student_lookup = {}
    for e in embeddings:
        try:
            vec = np.array(json.loads(e.embedding_vector), dtype=float)
            student_id_str = str(e.student.student_id)
            student_lookup[student_id_str] = e.student
            gallery.append(
                PersonProfile(
                    person_id=student_id_str,
                    display_name=e.student.full_name,
                    embedding=EmbeddingVector(values=vec)
                )
            )
        except Exception:
            continue

    if not gallery:
        return Response({'error': 'no enrolled embeddings available'}, status=status.HTTP_400_BAD_REQUEST)

    output_dir = os.path.join(settings.MEDIA_ROOT, "attendance_results")
    os.makedirs(output_dir, exist_ok=True)

    # Use warm pre-loaded AI model instances & configured Matcher
    matcher = Matcher(AIEngineConfig(similarity_threshold=threshold))

    all_present_students = {}
    unknown_count = 0
    annotated_images = []
    count = 1

    # --- Timing accumulators -------------------------------------------------
    # Totals across the whole request, broken down by ai_engine call type.
    timing_totals = {
        'detect_seconds': 0.0,
        'embed_seconds': 0.0,
        'match_seconds': 0.0,
    }
    # Per-image breakdown, appended to as each classroom photo is processed.
    per_image_timing = []

    # Date string for structured filename
    date_filename_str = now.strftime("%Y%m%d_%H%M%S")
    clean_dept = "".join(c for c in str(department) if c.isalnum())
    clean_year = "".join(c for c in str(year) if c.isalnum())
    clean_sec = "".join(c for c in str(section) if c.isalnum())

    try:
        for image_file in image_files:
            print("Image Processing:", count)

            # Load uploaded image (RGB) and convert to BGR ONCE
            rgb_image = load_image_from_upload(image_file)
            bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

            # Pre-scale oversized camera photos to max 1920px (1080p) while preserving aspect ratio
            bgr_image = resize_image_max_dim(bgr_image, max_dim=1920)
            image = ImageProcessor.load(bgr_image)

            # --- Timed: Detector.detect ---
            t0 = time.perf_counter()
            detections, backend_faces = GLOBAL_DETECTOR.detect(image)
            detect_seconds = time.perf_counter() - t0
            timing_totals['detect_seconds'] += detect_seconds
            print(f"  [timing] Detector.detect() image {count}: {detect_seconds:.4f}s "
                  f"({len(detections)} face(s))")

            # --- Timed: Embedder.embed ---
            t0 = time.perf_counter()
            sdk_embeddings = GLOBAL_EMBEDDER.embed(detections, backend_faces)
            embed_seconds = time.perf_counter() - t0
            timing_totals['embed_seconds'] += embed_seconds
            print(f"  [timing] Embedder.embed() image {count}: {embed_seconds:.4f}s "
                  f"({len(sdk_embeddings)} embedding(s))")

            if debug_mode and diagnostics is not None:
                diagnostics['num_detections'] += len(detections)

            match_seconds_this_image = 0.0
            match_calls_this_image = 0

            for sdk_emb, det in zip(sdk_embeddings, detections):
                try:
                    # --- Timed: Matcher.match (per face) ---
                    t0 = time.perf_counter()
                    result = matcher.match(sdk_emb, gallery)
                    match_call_seconds = time.perf_counter() - t0
                    match_seconds_this_image += match_call_seconds
                    match_calls_this_image += 1
                    timing_totals['match_seconds'] += match_call_seconds
                except Exception as match_err:
                    continue

                matched = result.matched
                best_score = float(result.similarity)
                best_student = student_lookup.get(result.person.person_id) if result.person else None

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

                if debug_mode and diagnostics is not None:
                    diagnostics['faces'].append({
                        'vector_len': len(sdk_emb.embedding.values),
                        'best_score': best_score,
                        'best_student_id': str(best_student.student_id) if best_student is not None else None,
                        'matched': matched,
                        'match_seconds': round(match_call_seconds, 6),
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

            print(f"  [timing] Matcher.match() image {count}: "
                  f"{match_seconds_this_image:.4f}s total across {match_calls_this_image} call(s)")

            # Draw bottom-right watermark with Dept, Year, Sec, and Date/Time
            timestamp_watermark_str = now.strftime("%Y-%m-%d %H:%M:%S")
            draw_image_watermark(bgr_image, department, year, section, timestamp_watermark_str)

            # Option 1 Structured Filename: [Dept]_[Year]_[Section]_[YYYYMMDD]_[HHMMSS]_[PhotoNum].jpg
            filename = f"{clean_dept}_{clean_year}_{clean_sec}_{date_filename_str}_{count}.jpg"
            filepath = os.path.join(output_dir, filename)

            # Save BGR image directly with zero color re-conversions
            cv2.imwrite(filepath, bgr_image)
            annotated_images.append(
                request.build_absolute_uri(f"{settings.MEDIA_URL}attendance_results/{filename}")
            )

            image_total_seconds = time.perf_counter() - image_start
            per_image_timing.append({
                'image_index': count,
                'filename': filename,
                'num_faces_detected': len(detections),
                'detect_seconds': round(detect_seconds, 4),
                'embed_seconds': round(embed_seconds, 4),
                'match_seconds': round(match_seconds_this_image, 4),
                'match_calls': match_calls_this_image,
                'image_total_seconds': round(image_total_seconds, 4),
            })

            print(f"Processed image {count}: {filename} (total {image_total_seconds:.4f}s)")
            count += 1

    except Exception as ex:
        return Response(
            {'error': 'failed to process classroom image', 'detail': str(ex)},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )

    # Build full attendance list for EVERY student in the roster
    attendance_rows = []

    for student in roster_students:
        student_id_str = str(student.student_id)
        match = all_present_students.get(student_id_str)
        is_present = match is not None
        similarity = round(float(match['similarity']), 4) if is_present else None

        attendance_rows.append({
            'student_id': student.student_id,
            'roll_number': student.roll_number,
            'display_name': student.full_name,
            'department': student.department,
            'year': student.year,
            'section': student.section,
            'status': 'present' if is_present else 'absent',
            'similarity': similarity,
        })

        # Provisional save — overwritten later by api_attendance_update if faculty edits.
        Attendance.objects.update_or_create(
            student=student,
            date__date=now.date(),
            defaults={
                'present': is_present,
                'similarity': similarity,
                'date': now,
            }
        )

    # Sort order: absent first, then present; within each group, by roll_number.
    status_order = {'absent': 0, 'present': 1}
    attendance_rows.sort(key=lambda r: (status_order[r['status']], r['roll_number']))

    total_students = len(roster_students)
    present_count = sum(1 for r in attendance_rows if r['status'] == 'present')
    absent_count = total_students - present_count

    elapsed_seconds = round(time.perf_counter() - start_time, 2)

    # Round the aggregated ai_engine timing totals for the response payload.
    timing_totals_rounded = {k: round(v, 4) for k, v in timing_totals.items()}
    ai_engine_seconds = round(
        timing_totals['detect_seconds'] + timing_totals['embed_seconds'] + timing_totals['match_seconds'],
        4
    )
    overhead_seconds = round(elapsed_seconds - ai_engine_seconds, 4)

    print(f"Attendance processing completed in {elapsed_seconds}s "
          f"(detect={timing_totals_rounded['detect_seconds']}s, "
          f"embed={timing_totals_rounded['embed_seconds']}s, "
          f"match={timing_totals_rounded['match_seconds']}s, "
          f"other={overhead_seconds}s)")

    resp = {
        'summary': {
            'total_students': total_students,
            'present': present_count,
            'absent': absent_count,
            'unknown': unknown_count,
            'processing_time_seconds': elapsed_seconds,
        },
        'attendance': attendance_rows,
        'annotated_images': annotated_images,
        'processing_time_seconds': elapsed_seconds,
        # Always-on high-level timing breakdown for each ai_engine call type,
        # plus a per-image breakdown so slow photos are easy to spot.
        'timing': {
            'total_seconds': elapsed_seconds,
            'ai_engine_seconds': ai_engine_seconds,
            'other_seconds': overhead_seconds,
            'detect_seconds': timing_totals_rounded['detect_seconds'],
            'embed_seconds': timing_totals_rounded['embed_seconds'],
            'match_seconds': timing_totals_rounded['match_seconds'],
            'per_image': per_image_timing,
        },
    }

    if debug_mode and diagnostics is not None:
        resp['diagnostics'] = diagnostics
        resp['threshold'] = threshold
        resp['gallery'] = [
            {'student_id': p.person_id, 'num_embeddings': 1}
            for p in gallery
        ]

    return Response(resp, status=status.HTTP_200_OK)


@csrf_exempt
@api_view(['POST'])
def api_attendance_update(request):
    """Apply manual attendance corrections after faculty review.

    Expected JSON body:
    {
        "attendance": [
            {"student_id": 15, "status": "present"},
            {"student_id": 18, "status": "absent"}
        ]
    }

    Overwrites today's Attendance record for each listed student. Supports
    toggling in either direction (present<->absent) with no restrictions.
    Manually-set records have `similarity` cleared to null.
    """
    updates = request.data.get('attendance')

    if not isinstance(updates, list) or not updates:
        return Response(
            {'error': 'attendance must be a non-empty list of {student_id, status}'},
            status=status.HTTP_400_BAD_REQUEST
        )

    now = timezone.now()
    valid_statuses = {'present', 'absent'}

    for item in updates:
        student_id = item.get('student_id') if isinstance(item, dict) else None
        item_status = item.get('status') if isinstance(item, dict) else None

        if student_id is None or item_status not in valid_statuses:
            return Response(
                {'error': f'invalid attendance entry: {item}'},
                status=status.HTTP_400_BAD_REQUEST
            )

        try:
            student = Student.objects.get(student_id=student_id)
        except Student.DoesNotExist:
            return Response(
                {'error': f'student_id {student_id} not found'},
                status=status.HTTP_400_BAD_REQUEST
            )

        Attendance.objects.update_or_create(
            student=student,
            date__date=now.date(),
            defaults={
                'present': item_status == 'present',
                'similarity': None,
                'date': now,
            }
        )

    return Response(
        {'success': True, 'message': 'Attendance updated successfully.'},
        status=status.HTTP_200_OK
    )
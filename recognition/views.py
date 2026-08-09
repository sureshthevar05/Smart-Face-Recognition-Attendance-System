from django.shortcuts import render, redirect
from .models import FaceEmbeddingQueue, Student, FaceEmbedding, Attendance

# DRF imports
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.response import Response
from rest_framework import status

import json
from django.utils import timezone
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt

import os
import uuid
import cv2
import numpy as np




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

    try:
        from .ai_wrapper import ImageProcessor, Detector, Embedder, load_image_from_upload, extract_bbox, draw_detection
    except Exception as ex:
        return Response({'error': 'failed to initialize ai_engine', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    detector = Detector()
    embedder = Embedder()

    vectors = []
    for img in images:
        try:
            image_array = load_image_from_upload(img)
            image = ImageProcessor.load(image_array)
            detections, backend_faces = detector.detect(image)
            sdk_embeddings = embedder.embed(detections, backend_faces)
            # to validate the the embeeding
            for sdk_emb in sdk_embeddings:
                emb_vec = sdk_emb.embedding.values
                try:
                    vec_array = np.asarray(emb_vec, dtype=float)
                except Exception:
                    vec_array = np.asarray(list(emb_vec), dtype=float)

                if vec_array.ndim != 1:
                    vec_array = vec_array.flatten()

                if vec_array.size > 0:
                    vectors.append(vec_array)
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
#@parser_classes([MultiPartParser, FormParser])
def api_attendance(request):
    """Compute attendance from one or more classroom photos.
 
    Expected multipart form-data:
    - images: one or more classroom photo files
    - threshold: optional float similarity threshold (default 0.5)
    - debug: optional flag ('1'/'true'/'yes') to include diagnostics in the response
    - department, year, section: required, scope the roster + gallery
 
    Returns the full attendance session: summary stats (including an unknown-
    face count), the complete student roster with present/absent status, and
    annotated classroom images.
 
    NOTE: this endpoint provisionally SAVES attendance for every student in the
    roster (present from AI matches, absent for everyone else). Faculty review
    happens client-side; corrections are submitted to
    POST /api/attendance/update/, which overwrites these provisional records.
    Attendance is only "final" once that review step completes (or is skipped).
    """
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
 
    try:
        from .ai_wrapper import (
            ImageProcessor, Detector, Embedder,
            load_image_from_upload, extract_bbox, draw_detection,
        )
    except Exception as ex:
        return Response(
            {'error': 'failed to initialize ai_engine', 'detail': str(ex)},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )
 
    # --- Full roster for this department/year/section (EVERY student, not just enrolled) ---
    roster_students = list(
        Student.objects.filter(department=department, year=year, section=section)
    )
 
    if not roster_students:
        return Response(
            {'error': 'no students found for the given department/year/section'},
            status=status.HTTP_400_BAD_REQUEST
        )
 
    # --- Build matching gallery from students who actually have enrolled embeddings ---
    embeddings = FaceEmbedding.objects.select_related('student').filter(
        student__department=department,
        student__year=year,
        student__section=section,
    )
 
    numpy_gallery = []
    for e in embeddings:
        try:
            vec = np.asarray(json.loads(e.embedding_vector), dtype=np.float32)
            if vec.ndim != 1:
                vec = vec.flatten()
            norm = np.linalg.norm(vec)
            if norm == 0:
                continue
            vec = vec / norm
            numpy_gallery.append((e.student, vec))
        except Exception:
            continue
 
    if not numpy_gallery:
        return Response({'error': 'no enrolled embeddings available'}, status=status.HTTP_400_BAD_REQUEST)
 
    output_dir = os.path.join(settings.MEDIA_ROOT, "attendance_results")
    os.makedirs(output_dir, exist_ok=True)
 
    detector = Detector()
    embedder = Embedder()
 
    all_present_students = {}   # student_id (str) -> {similarity, student}
    unknown_count = 0
    annotated_images = []
    count = 1
 
    try:
        for image_file in image_files:
            print("Image Processing:", count)
 
            image_array = load_image_from_upload(image_file)
            annotated_image = image_array.copy()
            image = ImageProcessor.load(image_array)
 
            detections, backend_faces = detector.detect(image)
            sdk_embeddings = embedder.embed(detections, backend_faces)
 
            if debug_mode and diagnostics is not None:
                diagnostics['num_detections'] += len(detections)
 
            for sdk_emb, det in zip(sdk_embeddings, detections):
 
                try:
                    q = np.asarray(sdk_emb.embedding.values, dtype=float)
                except Exception:
                    continue
 
                if q.ndim != 1:
                    q = q.flatten()
 
                qnorm = np.linalg.norm(q)
                if qnorm == 0:
                    continue
                q = q / qnorm
 
                best_score = -1.0
                best_student = None
 
                for student_obj, mean_vec in numpy_gallery:
                    if mean_vec.shape != q.shape:
                        continue
                    score = float(np.dot(q, mean_vec))
                    if score > best_score:
                        best_score = score
                        best_student = student_obj
 
                matched = best_student is not None and best_score >= threshold
 
                if matched:
                    label = f"{best_student.full_name} {best_score:.2f}"
                else:
                    label = f"Unknown {best_score:.2f}"
 
                try:
                    bbox = extract_bbox(det)
                except Exception:
                    bbox = None
 
                if bbox:
                    draw_detection(annotated_image, bbox, label, matched)
 
                if debug_mode and diagnostics is not None:
                    diagnostics['faces'].append({
                        'vector_len': int(q.shape[0]),
                        'best_score': float(best_score),
                        'best_student_id': str(best_student.student_id) if best_student is not None else None,
                        'matched': matched,
                    })
 
                if matched:
                    student_id = str(best_student.student_id)
                    if (
                        student_id not in all_present_students
                        or best_score > all_present_students[student_id]['similarity']
                    ):
                        all_present_students[student_id] = {
                            'similarity': best_score,
                            'student': best_student,
                        }
                else:
                    # Unmatched face -> just tally it, no per-face detail returned.
                    unknown_count += 1
 
            # save this image's annotated result
            filename = f"{uuid.uuid4().hex}.jpg"
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
            annotated_images.append(
                request.build_absolute_uri(f"{settings.MEDIA_URL}attendance_results/{filename}")
            )
            print("Processed image", count)
            count += 1
 
    except Exception as ex:
        return Response(
            {'error': 'failed to process classroom image', 'detail': str(ex)},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )
 
    # --- Build the full attendance list for EVERY student in the roster ---
    now = timezone.now()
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
 
    # Required sort order: absent first, then present; within each group, by roll_number.
    status_order = {'absent': 0, 'present': 1}
    attendance_rows.sort(key=lambda r: (status_order[r['status']], r['roll_number']))
 
    total_students = len(roster_students)
    present_count = sum(1 for r in attendance_rows if r['status'] == 'present')
    absent_count = total_students - present_count
 
    resp = {
        'summary': {
            'total_students': total_students,
            'present': present_count,
            'absent': absent_count,
            'unknown': unknown_count,
        },
        'attendance': attendance_rows,
        'annotated_images': annotated_images,
    }
 
    if debug_mode and diagnostics is not None:
        resp['diagnostics'] = diagnostics
        resp['threshold'] = threshold
        resp['gallery'] = [
            {'student_id': s.student_id, 'num_embeddings': FaceEmbedding.objects.filter(student=s).count()}
            for s, _ in numpy_gallery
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
    toggling in either direction (present<->absent) with no restrictions, per
    spec section 8. Manually-set records have `similarity` cleared to null,
    since they no longer reflect an AI-scored match.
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
 
import os
import multiprocessing
import onnxruntime as ort
from datetime import datetime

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
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from .models import (
    FaceEmbeddingQueue, Student, FaceEmbedding, Attendance,
    Faculty, Timetable, PeriodTime, AttendanceSession, Course,
    SessionImage
)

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
from .ai_wrapper import load_image_from_upload, extract_bbox, draw_detection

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


def new_index(request):
    """Serve new_frontend.html for API testing."""
    html_path = os.path.join(settings.BASE_DIR, "frontend", "new_frontend.html")
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return HttpResponse(f.read(), content_type="text/html")
    except Exception as ex:
        return HttpResponse(f"Error loading new_frontend.html: {ex}", status=500)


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


# --- PHASE 2 APIs ---

@csrf_exempt
@api_view(['POST'])
def api_login(request):
    """Mock login using Faculty ID for both username and password."""
    import json
    try:
        if request.content_type == 'application/json':
            data = json.loads(request.body)
            username = data.get('username', '')
            password = data.get('password', '')
        else:
            username = request.data.get('username', '')
            password = request.data.get('password', '')

        # Fallback for "employee_id" if frontend sends that instead of username
        if not username:
            username = request.data.get('employee_id', '')

        if not username or not password:
            return Response({'error': 'Username and password required'}, status=status.HTTP_400_BAD_REQUEST)

        if username != password:
            return Response({'error': 'Invalid credentials (use Faculty ID for both)'}, status=status.HTTP_401_UNAUTHORIZED)

        try:
            faculty = Faculty.objects.get(employee_id=username)
            return Response({
                'success': True,
                'faculty_id': faculty.employee_id,
                'full_name': faculty.full_name,
                'department': faculty.department
            }, status=status.HTTP_200_OK)
        except Faculty.DoesNotExist:
            return Response({'error': 'Faculty ID not found in database'}, status=status.HTTP_404_NOT_FOUND)

    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(['GET'])
def api_timetable(request):
    """Returns the timetable for a specific faculty on a specific date (injects free periods)."""
    faculty_id = request.query_params.get('faculty_id')
    
    # Auto-default to today's date if not provided
    date_str = request.query_params.get('date')
    if not date_str:
        date_str = timezone.localtime(timezone.now()).date().strftime("%Y-%m-%d")

    semester = request.query_params.get('semester', 'Odd 2026') # Defaulting for hackathon

    if not faculty_id:
        return Response({'error': 'faculty_id is a required parameter'}, status=status.HTTP_400_BAD_REQUEST)

    try:
        date_obj = datetime.strptime(date_str, "%Y-%m-%d").date()
        day_of_week = date_obj.strftime("%A") # e.g., 'Monday'
    except ValueError:
        return Response({'error': 'Invalid date format, use YYYY-MM-DD'}, status=status.HTTP_400_BAD_REQUEST)

    # Get master periods (1-7)
    periods = PeriodTime.objects.all().order_by('period_number')
    
    # Get actual classes for this faculty on this day
    timetable_slots = Timetable.objects.filter(
        faculty__employee_id=faculty_id,
        day_of_week=day_of_week,
        semester=semester
    ).select_related('course', 'period')

    slots_by_period = {t.period.period_number: t for t in timetable_slots}

    response_data = {
        'date': date_str,
        'day_of_week': day_of_week,
        'timetable': []
    }

    for p in periods:
        slot_info = {
            'period': p.period_number,
            'time': f"{p.start_time.strftime('%I:%M %p')} - {p.end_time.strftime('%I:%M %p')}"
        }

        if p.period_number in slots_by_period:
            t = slots_by_period[p.period_number]
            
            # Check if attendance session exists for today
            session = AttendanceSession.objects.filter(timetable_slot=t, date=date_obj).first()
            
            # Smart locking logic based on clock time
            if session and session.status == 'Completed':
                slot_status = 'Completed'
            else:
                now_local = timezone.localtime(timezone.now())
                today_date = now_local.date()
                now_time = now_local.time()
                
                if date_obj < today_date:
                    slot_status = 'Locked' # Missed/past
                elif date_obj > today_date:
                    slot_status = 'Locked' # Future
                else:
                    if now_time >= p.start_time:
                        slot_status = 'Pending' # Class has started, faculty can click it
                    else:
                        slot_status = 'Locked' # Class hasn't started yet today

            slot_info.update({
                'is_free': False,
                'timetable_slot_id': t.id,
                'course_code': t.course.course_code,
                'course_name': t.course.course_name,
                'target_department': t.target_department,
                'target_year': t.target_year,
                'target_section': t.target_section,
                'status': slot_status
            })
        else:
            slot_info.update({
                'is_free': True,
                'status': 'Locked'
            })
            
        response_data['timetable'].append(slot_info)

    return Response(response_data, status=status.HTTP_200_OK)


@api_view(['GET'])
def api_attendance_history(request):
    """Returns past attendance records for a faculty member."""
    faculty_id = request.query_params.get('faculty_id')
    
    if not faculty_id:
        return Response({'error': 'faculty_id is required'}, status=status.HTTP_400_BAD_REQUEST)

    # Filter sessions by faculty
    sessions = AttendanceSession.objects.filter(
        timetable_slot__faculty__employee_id=faculty_id
    ).select_related('timetable_slot__course', 'timetable_slot__period').prefetch_related('images').order_by('-date', 'timetable_slot__period__period_number')

    history = []
    for s in sessions:
        t = s.timetable_slot
        # Dynamically rebuild the URL using the current request host, in case the original was saved with 127.0.0.1
        images = []
        for img in s.images.all():
            from urllib.parse import urlparse
            path = urlparse(img.image_url).path
            images.append(request.build_absolute_uri(path))

        history.append({
            'session_id': s.id,
            'course_code': t.course.course_code,
            'course_name': t.course.course_name,
            'class_group': f"{t.target_department} {t.target_year} {t.target_section}",
            'date': s.date.strftime("%d %b %Y"),
            'time': f"{t.period.start_time.strftime('%I:%M %p')} - {t.period.end_time.strftime('%I:%M %p')}",
            'status': s.status,
            'total_students': s.total_students,
            'present': s.present_count,
            'absent': s.absent_count,
            'unknown': s.unknown_count,
            'annotated_images': images
        })

    return Response(history, status=status.HTTP_200_OK)


# --- ORIGINAL APIs ---

@api_view(['POST'])
@parser_classes([MultiPartParser, FormParser])
def api_enrollments(request):
    """Enroll a student by roll_number with 1-5 images. Stores embeddings in FaceEmbedding."""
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
    """Compute attendance from classroom photos and bind it to a Timetable Session (Phase 2)."""
    start_time = time.perf_counter()
    now = timezone.now()

    image_files = request.FILES.getlist('images')
    if not image_files:
        return Response({'error': 'images are required'}, status=status.HTTP_400_BAD_REQUEST)

    timetable_slot_id = request.data.get('timetable_slot_id')
    date_str = request.data.get('date') # Expected YYYY-MM-DD

    if not timetable_slot_id or not date_str:
        return Response({'error': 'timetable_slot_id and date are required'}, status=status.HTTP_400_BAD_REQUEST)

    try:
        timetable_slot = Timetable.objects.select_related('period').get(id=timetable_slot_id)
        class_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    except Timetable.DoesNotExist:
        return Response({'error': 'Invalid timetable_slot_id'}, status=status.HTTP_404_NOT_FOUND)
    except ValueError:
        return Response({'error': 'Invalid date format'}, status=status.HTTP_400_BAD_REQUEST)

    # 1. Validate Day of Week
    request_day = class_date.strftime("%A")
    if timetable_slot.day_of_week != request_day:
        return Response(
            {'error': f"Cannot process attendance: This class is scheduled for {timetable_slot.day_of_week}, but you requested {request_day}."},
            status=status.HTTP_400_BAD_REQUEST
        )
        
    # 2. Validate Time Lock (only if processing today's attendance)
    now_local = timezone.localtime(timezone.now())
    if class_date == now_local.date():
        if now_local.time() < timetable_slot.period.start_time:
            return Response(
                {'error': f"Cannot process attendance: This class has not started yet. It starts at {timetable_slot.period.start_time.strftime('%I:%M %p')}."},
                status=status.HTTP_400_BAD_REQUEST
            )

    try:
        threshold = float(request.data.get('threshold', 0.45))
    except Exception:
        threshold = 0.5

    debug_mode = str(request.data.get('debug', '')).lower() in ('1', 'true', 'yes')
    diagnostics = {'num_detections': 0, 'faces': []} if debug_mode else None

    department = timetable_slot.target_department
    year = timetable_slot.target_year
    section = timetable_slot.target_section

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

    output_dir = os.path.join(settings.MEDIA_ROOT, "attendance_results")
    os.makedirs(output_dir, exist_ok=True)

    # Use warm pre-loaded AI model instances & configured Matcher
    matcher = Matcher(AIEngineConfig(similarity_threshold=threshold))

    all_present_students = {}
    unknown_count = 0
    annotated_images = []
    count = 1

    date_filename_str = now.strftime("%Y%m%d_%H%M%S")
    clean_dept = "".join(c for c in str(department) if c.isalnum())
    clean_year = "".join(c for c in str(year) if c.isalnum())
    clean_sec = "".join(c for c in str(section) if c.isalnum())

    try:
        for image_file in image_files:
            print(f"Processing image {count} / {len(image_files)}...")
            rgb_image = load_image_from_upload(image_file)
            bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            bgr_image = resize_image_max_dim(bgr_image, max_dim=1920)
            image = ImageProcessor.load(bgr_image)

            detections, backend_faces = GLOBAL_DETECTOR.detect(image)
            sdk_embeddings = GLOBAL_EMBEDDER.embed(detections, backend_faces)

            if debug_mode and diagnostics is not None:
                diagnostics['num_detections'] += len(detections)

            for sdk_emb, det in zip(sdk_embeddings, detections):
                try:
                    result = matcher.match(sdk_emb, gallery)
                except Exception:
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
            annotated_images.append(
                request.build_absolute_uri(f"{settings.MEDIA_URL}attendance_results/{filename}")
            )
            count += 1

    except Exception as ex:
        return Response({'error': 'failed to process classroom image', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    total_students = len(roster_students)
    present_count = len(all_present_students)
    absent_count = total_students - present_count

    # 1. Create or Get the Session
    session, _ = AttendanceSession.objects.get_or_create(
        timetable_slot=timetable_slot,
        date=class_date,
        defaults={
            'status': 'Completed',
            'total_students': total_students,
            'present_count': present_count,
            'absent_count': absent_count,
            'unknown_count': unknown_count
        }
    )
    # Update stats if session already existed and is being re-run
    session.status = 'Completed'
    session.total_students = total_students
    session.present_count = present_count
    session.absent_count = absent_count
    session.unknown_count = unknown_count
    session.save()

    # 1.5 Save Annotated Images to DB
    SessionImage.objects.filter(session=session).delete()
    for img_url in annotated_images:
        SessionImage.objects.create(session=session, image_url=img_url)

    # 2. Build full attendance list and save to DB
    attendance_rows = []
    
    # Delete previous attendance records for this session to avoid duplicates on re-run
    Attendance.objects.filter(session=session).delete()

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

        # Save to DB linking to session
        Attendance.objects.create(
            session=session,
            student=student,
            present=is_present,
            similarity=similarity
        )

    # Sort order: absent first, then present; within each group, by roll_number.
    status_order = {'absent': 0, 'present': 1}
    attendance_rows.sort(key=lambda r: (status_order[r['status']], r['roll_number']))

    elapsed_seconds = round(time.perf_counter() - start_time, 2)
    print(f"Total processing time: {elapsed_seconds} seconds")

    resp = {
        'session_id': session.id,
        'summary': {
            'total_students': total_students,
            'present': present_count,
            'absent': absent_count,
            'unknown': unknown_count,
            'processing_time_seconds': elapsed_seconds,
        },
        'attendance': attendance_rows,
        'annotated_images': annotated_images,
    }

    return Response(resp, status=status.HTTP_200_OK)


@csrf_exempt
@api_view(['POST'])
def api_attendance_update(request):
    """Apply manual attendance corrections after faculty review (Phase 2)."""
    session_id = request.data.get('session_id')
    updates = request.data.get('attendance')

    if not session_id:
        return Response({'error': 'session_id is required'}, status=status.HTTP_400_BAD_REQUEST)

    if not isinstance(updates, list) or not updates:
        return Response({'error': 'attendance must be a non-empty list of {student_id, status}'}, status=status.HTTP_400_BAD_REQUEST)

    try:
        session = AttendanceSession.objects.get(id=session_id)
    except AttendanceSession.DoesNotExist:
        return Response({'error': 'Invalid session_id'}, status=status.HTTP_404_NOT_FOUND)

    valid_statuses = {'present', 'absent'}

    for item in updates:
        student_id = item.get('student_id')
        item_status = item.get('status')

        if student_id is None or item_status not in valid_statuses:
            return Response({'error': f'invalid attendance entry: {item}'}, status=status.HTTP_400_BAD_REQUEST)

        try:
            student = Student.objects.get(student_id=student_id)
        except Student.DoesNotExist:
            continue

        # Update the specific Attendance record for this session
        Attendance.objects.update_or_create(
            session=session,
            student=student,
            defaults={
                'present': item_status == 'present',
                'similarity': None,
            }
        )

    # Recompute session totals
    total = session.total_students
    present = Attendance.objects.filter(session=session, present=True).count()
    session.present_count = present
    session.absent_count = total - present
    session.save()

    return Response(
        {'success': True, 'message': 'Attendance updated successfully.'},
        status=status.HTTP_200_OK
    )

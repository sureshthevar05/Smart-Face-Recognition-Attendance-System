import os
import multiprocessing
import uuid
import onnxruntime as ort
from datetime import datetime, timedelta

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

from .image_utils import load_image_from_upload, get_image_capture_time
from django.shortcuts import render, redirect
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from .models import (
    FaceEmbeddingQueue, Student, FaceEmbedding, Attendance,
    Faculty, Timetable, PeriodTime, AttendanceSession, Course,
    SessionImage
)

# DRF imports
from rest_framework.decorators import api_view, parser_classes, permission_classes
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.response import Response
from rest_framework import status

import json
import time
from django.utils import timezone

from django.contrib.auth import authenticate
from rest_framework_simplejwt.tokens import RefreshToken
from rest_framework.permissions import IsAuthenticated, AllowAny
from .models import PasswordResetOTP
import random

from django.conf import settings
from django.core.mail import send_mail

import uuid
import cv2
import numpy as np

# Supporting helper functions
from .image_utils import (
    load_image_from_upload, 
    extract_bbox, 
    draw_detection, 
    resize_image_max_dim, 
    draw_image_watermark
)

# Direct Native SDK Core & Schemas (thread-safe, high-speed C++ matching)
from ai_engine import Matcher, ImageProcessor, AIEngineConfig
from ai_engine.schemas import PersonProfile, EmbeddingVector
from .ai_models import GLOBAL_DETECTOR, GLOBAL_EMBEDDER
from .async_tasks import enqueue_attendance_job, process_attendance_pipeline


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




# --- PHASE 2 APIs ---

@csrf_exempt
@api_view(['POST'])
@permission_classes([AllowAny])
def api_login(request):
    import json
    try:
        if request.content_type == 'application/json':
            data = json.loads(request.body)
            username = data.get('username', '')
            password = data.get('password', '')
        else:
            username = request.data.get('username', '')
            password = request.data.get('password', '')
    except Exception:
        username = request.data.get('username', '')
        password = request.data.get('password', '')

    if not username:
        username = request.data.get('employee_id', '')

    if not username or not password:
        return Response({'error': 'Username and password required'}, status=status.HTTP_400_BAD_REQUEST)

    user = authenticate(username=username, password=password)
    if not user:
        return Response({'error': 'Invalid credentials'}, status=status.HTTP_401_UNAUTHORIZED)
        
    try:
        faculty = user.faculty
    except:
        return Response({'error': 'User has no associated faculty profile'}, status=status.HTTP_401_UNAUTHORIZED)

    refresh = RefreshToken.for_user(user)
    
    return Response({
        'token': str(refresh.access_token),
        'access': str(refresh.access_token),
        'refresh': str(refresh),
        'faculty': {
            'id': faculty.id,
            'employee_id': faculty.employee_id,
            'full_name': faculty.full_name,
            'designation': faculty.designation,
            'department': faculty.department,
            'gender': faculty.gender,
            'is_admin': faculty.is_admin
        }
    })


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


# --- ORIGINAL APIs ---

import os

from django.contrib.auth import authenticate
from rest_framework_simplejwt.tokens import RefreshToken
from rest_framework.permissions import IsAuthenticated, AllowAny
from .models import PasswordResetOTP
import random

from django.conf import settings
from django.core.mail import send_mail

@api_view(['POST'])
@parser_classes([MultiPartParser, FormParser])
def api_enrollments(request):
    """Enroll a student and save images to gallery. Stores embeddings in FaceEmbedding."""
    roll_number = request.data.get('roll_number')
    department = request.data.get('department')
    year = request.data.get('year')
    section = request.data.get('section')
    full_name = request.data.get('full_name')

    if not all([roll_number, department, year, section, full_name]):
        return Response({'error': 'roll_number, department, year, section, and full_name are required'}, status=status.HTTP_400_BAD_REQUEST)

    # Get or create student
    student, created = Student.objects.get_or_create(
        roll_number=roll_number,
        defaults={
            'full_name': full_name,
            'department': department,
            'year': year,
            'section': section,
            'email': f"{roll_number.lower()}@student.hits.edu",
            'user_id': roll_number
        }
    )
    if not created:
        student.full_name = full_name
        student.department = department
        student.year = year
        student.section = section
        student.save()

    images = request.FILES.getlist('images')
    if not images:
        return Response({'error': 'At least one image is required (field name "images")'}, status=status.HTTP_400_BAD_REQUEST)
    if len(images) > 5:
        return Response({'error': 'Maximum 5 images allowed'}, status=status.HTTP_400_BAD_REQUEST)

    class_name = f"{department} {year} {section}"
    gallery_path = os.path.join(settings.BASE_DIR, 'gallery', class_name, roll_number)
    os.makedirs(gallery_path, exist_ok=True)

    vectors = []
    for idx, img in enumerate(images, start=1):
        try:
            # Save image to file system
            file_extension = img.name.split('.')[-1] if '.' in img.name else 'jpg'
            file_name = f"img{idx}.{file_extension}"
            file_path = os.path.join(gallery_path, file_name)
            
            with open(file_path, 'wb+') as destination:
                for chunk in img.chunks():
                    destination.write(chunk)

            # Important: Reset file pointer after reading it for saving
            img.seek(0)

            image_array = load_image_from_upload(img)
            image_array = resize_image_max_dim(image_array, max_dim=1920)
            bgr_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            image = ImageProcessor.load(bgr_image)
            detections, backend_faces = GLOBAL_DETECTOR.detect(image)

            if len(detections) != 1:
                return Response(
                    {'error': f'Exactly one face must be present for enrollment in {file_name}, found {len(detections)}.'},
                    status=status.HTTP_400_BAD_REQUEST
                )

            sdk_embeddings = GLOBAL_EMBEDDER.embed(detections, backend_faces)
            vectors.append(sdk_embeddings[0].embedding.values)
        except Exception as ex:
            return Response({'error': f'processing failed for an image ({file_name})', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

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

    """# 3. EXIF Timestamp Validation (Ensure photos were taken during the class period)
    slot_start_dt = datetime.combine(class_date, timetable_slot.period.start_time)
    slot_end_dt = datetime.combine(class_date, timetable_slot.period.end_time)
    tolerance = timedelta(minutes=15) # Allow 15 mins before or after
    
    capture_times_str = request.data.getlist('capture_times')
    
    for idx, img_file in enumerate(image_files):
        capture_time = None
        
        # 1. Check if the frontend successfully extracted the EXIF and passed it as text
        if capture_times_str and len(capture_times_str) > idx and capture_times_str[idx] != "MISSING":
            try:
                capture_time = datetime.strptime(capture_times_str[idx].strip(), "%Y:%m:%d %H:%M:%S")
            except Exception:
                pass
                
        # 2. Fallback: Parse the raw image file (Useful if uploaded from web portal instead of mobile app)
        if not capture_time:
            capture_time = get_image_capture_time(img_file)

        if not capture_time:
            return Response(
                {'error': f"Image '{img_file.name}' is missing timestamp metadata (EXIF). Please take a fresh photo with the camera app."},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Check if capture time is within the allowed window
        if capture_time < (slot_start_dt - tolerance) or capture_time > (slot_end_dt + tolerance):
            return Response(
                {'error': f"Image '{img_file.name}' was taken at {capture_time.strftime('%I:%M %p')}, but the class is scheduled from {timetable_slot.period.start_time.strftime('%I:%M %p')} to {timetable_slot.period.end_time.strftime('%I:%M %p')}."},
                status=status.HTTP_400_BAD_REQUEST
            )"""

    try:
        threshold = float(request.data.get('threshold', 0.45))
    except Exception:
        threshold = 0.5

    debug_mode = str(request.data.get('debug', '')).lower() in ('1', 'true', 'yes')
    department = timetable_slot.target_department
    year = timetable_slot.target_year
    section = timetable_slot.target_section

    # Quick validation of roster
    roster_count = Student.objects.filter(department=department, year=year, section=section).count()
    if roster_count == 0:
        return Response(
            {'error': 'no students found for the given department/year/section'},
            status=status.HTTP_400_BAD_REQUEST
        )

    # Save uploaded files to media/attendance_uploads/ for asynchronous worker processing
    upload_dir = os.path.join(settings.MEDIA_ROOT, "attendance_uploads")
    os.makedirs(upload_dir, exist_ok=True)
    saved_image_paths = []
    for idx, img_file in enumerate(image_files):
        ext = os.path.splitext(img_file.name)[1] or ".jpg"
        temp_name = f"upload_{timetable_slot.id}_{class_date.strftime('%Y%m%d')}_{uuid.uuid4().hex[:8]}_{idx}{ext}"
        temp_path = os.path.join(upload_dir, temp_name)
        with open(temp_path, 'wb+') as destination:
            for chunk in img_file.chunks():
                destination.write(chunk)
        saved_image_paths.append(temp_path)

    # Initialize or reset session to Processing state
    session, _ = AttendanceSession.objects.get_or_create(
        timetable_slot=timetable_slot,
        date=class_date,
        defaults={'status': 'Processing'}
    )
    session.status = 'Processing'
    session.error_message = None
    session.save(update_fields=['status', 'error_message'])

    is_async = str(request.data.get('async', request.query_params.get('async', 'true'))).lower() not in ('0', 'false', 'no')
    media_url_base = request.build_absolute_uri(settings.MEDIA_URL)

    if is_async:
        enqueue_attendance_job(
            session_id=session.id,
            image_paths=saved_image_paths,
            timetable_slot_id=timetable_slot.id,
            class_date_str=date_str,
            threshold=threshold,
            debug_mode=debug_mode,
            media_url_base=media_url_base
        )
        return Response({
            'session_id': session.id,
            'status': 'Processing',
            'message': 'Attendance processing queued successfully.'
        }, status=status.HTTP_202_ACCEPTED)
    else:
        process_attendance_pipeline(
            session_id=session.id,
            image_paths=saved_image_paths,
            timetable_slot_id=timetable_slot.id,
            class_date_str=date_str,
            threshold=threshold,
            debug_mode=debug_mode,
            media_url_base=media_url_base
        )
        session.refresh_from_db()
        return format_session_response(session)


def format_session_response(session):
    """Format full session payload for status check and synchronous completion."""
    if session.status in ['Pending', 'Processing']:
        return Response({
            'session_id': session.id,
            'status': session.status,
            'message': 'Attendance is currently being processed.'
        }, status=status.HTTP_200_OK)

    if session.status == 'Failed':
        return Response({
            'session_id': session.id,
            'status': 'Failed',
            'error': session.error_message or 'Processing failed'
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    records = Attendance.objects.select_related('student').filter(session=session)
    attendance_rows = []
    for r in records:
        attendance_rows.append({
            'student_id': r.student.student_id,
            'roll_number': r.student.roll_number,
            'display_name': r.student.full_name,
            'department': r.student.department,
            'year': r.student.year,
            'section': r.student.section,
            'status': 'present' if r.present else 'absent',
            'similarity': r.similarity,
        })
    status_order = {'absent': 0, 'present': 1}
    attendance_rows.sort(key=lambda r: (status_order[r['status']], r['roll_number']))

    pending_review = []
    if session.pending_review_data:
        try:
            pending_review = json.loads(session.pending_review_data)
        except Exception:
            pending_review = []

    annotated_images = [img.image_url for img in session.images.all()]

    return Response({
        'session_id': session.id,
        'status': 'Completed',
        'summary': {
            'total_students': session.total_students,
            'present': session.present_count,
            'absent': session.absent_count,
            'unknown': session.unknown_count,
            'processing_time_seconds': session.processing_time_seconds,
        },
        'attendance': attendance_rows,
        'annotated_images': annotated_images,
        'pending_review': pending_review,
    }, status=status.HTTP_200_OK)


@csrf_exempt
@api_view(['GET'])
def api_attendance_status(request, session_id):
    """Poll attendance session status and retrieve results once completed."""
    try:
        session = AttendanceSession.objects.get(id=session_id)
    except AttendanceSession.DoesNotExist:
        return Response({'error': 'Invalid session_id'}, status=status.HTTP_404_NOT_FOUND)

    return format_session_response(session)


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

from django.db.models import Sum, Count, Q, ExpressionWrapper, FloatField
from datetime import timedelta
from django.utils import timezone


@api_view(['GET'])
def api_attendance_history(request):
    """Returns past attendance records. If no faculty_id provided, acts like admin (all)."""
    faculty_id = request.query_params.get('faculty_id')
    
    # Filter sessions by faculty
    sessions = AttendanceSession.objects.all().select_related('timetable_slot__course', 'timetable_slot__period', 'timetable_slot__faculty').prefetch_related('images').order_by('-date', 'timetable_slot__period__period_number')
    
    if faculty_id:
        sessions = sessions.filter(timetable_slot__faculty__employee_id=faculty_id)

    sessions = sessions[:50] # limit to last 50 for admin

    history = []
    for s in sessions:
        t = s.timetable_slot
        images = []
        for img in s.images.all():
            if img.is_synced_to_drive:
                images.append(img.image_url)
            else:
                from urllib.parse import urlparse
                path = urlparse(img.image_url).path
                images.append(request.build_absolute_uri(path))

        records = Attendance.objects.filter(session=s).select_related('student')
        attendance_list = []
        for r in records:
            attendance_list.append({
                'student_id': r.student.student_id,
                'roll_number': r.student.roll_number,
                'display_name': r.student.full_name,
                'department': r.student.department,
                'year': r.student.year,
                'section': r.student.section,
                'status': 'present' if r.present else 'absent'
            })

        history.append({
            'session_id': s.id,
            'date': s.date.strftime('%d %b %Y'),
            'time': f"{t.period.start_time.strftime('%I:%M %p')} - {t.period.end_time.strftime('%I:%M %p')}",
            'status': s.status,
            'class_group': f"{t.target_department} {t.target_year} {t.target_section}",
            'course_code': t.course.course_code,
            'course_name': t.course.course_name,
            'period_number': t.period.period_number,
            'target_department': t.target_department,
            'target_year': t.target_year,
            'target_section': t.target_section,
            'faculty_name': t.faculty.full_name,
            'total_students': s.total_students,
            'present': s.present_count,
            'absent': s.absent_count,
            'unknown': s.unknown_count,
            'annotated_images': images,
            'attendance': attendance_list
        })

    return Response(history, status=status.HTTP_200_OK)


@api_view(["GET"])
def api_reports(request):
    """Generates insights and reports data for a faculty member."""
    faculty_id = request.query_params.get("faculty_id")
    days_param = int(request.query_params.get("days", 30))
    
    if not faculty_id:
        return Response({"error": "faculty_id is required"}, status=status.HTTP_400_BAD_REQUEST)

    now = timezone.now()
    current_period_start = (now - timedelta(days=days_param)).date()
    previous_period_start = (now - timedelta(days=days_param * 2)).date()

    sessions = AttendanceSession.objects.filter(
        timetable_slot__faculty__employee_id=faculty_id,
        status="Completed"
    )
    
    current_sessions = sessions.filter(date__gte=current_period_start, date__lte=now.date())
    previous_sessions = sessions.filter(date__gte=previous_period_start, date__lt=current_period_start)

    def calc_metrics(qs):
        agg = qs.aggregate(
            total_sessions=Count("id"),
            total_present=Sum("present_count"),
            total_students=Sum("total_students"),
            total_processing_time=Sum("processing_time_seconds")
        )
        total_sessions = agg["total_sessions"] or 0
        total_present = agg["total_present"] or 0
        total_students = agg["total_students"] or 0
        processing_time = agg["total_processing_time"] or 0.0
        
        overall_attendance = (total_present / total_students * 100) if total_students > 0 else 0
        manual_time = total_present * 6 
        time_saved = manual_time - processing_time if (manual_time - processing_time) > 0 else 0
        
        return {
            "total_sessions": total_sessions,
            "overall_attendance": overall_attendance,
            "processing_time": processing_time,
            "time_saved": time_saved,
            "manual_time": manual_time
        }

    current_metrics = calc_metrics(current_sessions)
    previous_metrics = calc_metrics(previous_sessions)

    def get_change(curr, prev):
        if prev == 0:
            return 100.0 if curr > 0 else 0.0
        return ((curr - prev) / prev) * 100.0

    key_insights = {
        "time_saved": {
            "value_seconds": current_metrics["time_saved"],
            "trend": get_change(current_metrics["time_saved"], previous_metrics["time_saved"])
        },
        "processing_time": {
            "value_seconds": current_metrics["processing_time"],
            "trend": get_change(current_metrics["processing_time"], previous_metrics["processing_time"])
        },
        "overall_attendance": {
            "value_percentage": current_metrics["overall_attendance"],
            "trend": current_metrics["overall_attendance"] - previous_metrics["overall_attendance"]
        },
        "total_sessions": {
            "value": current_metrics["total_sessions"],
            "trend": get_change(current_metrics["total_sessions"], previous_metrics["total_sessions"])
        },
        "manual_time": {
            "value_seconds": current_metrics["manual_time"]
        }
    }

    chart_data = []
    daily_stats = current_sessions.values("date").annotate(
        manual=ExpressionWrapper(Sum("present_count") * 6, output_field=FloatField()),
        app=Sum("processing_time_seconds")
    ).order_by("date")
    
    for stat in daily_stats:
        chart_data.append({
            "date": stat["date"].strftime("%b %d"),
            "manual_time": stat["manual"],
            "app_time": stat["app"]
        })

    at_risk_students = []
    student_stats = Attendance.objects.filter(
        session__in=sessions
    ).values(
        "student__student_id", "student__roll_number", "student__full_name", "student__section", 
        "session__timetable_slot__target_year", "session__timetable_slot__target_department",
        "session__timetable_slot__course__course_code", "session__timetable_slot__course__course_name"
    ).annotate(
        total_classes=Count("attendance_id"),
        classes_present=Count("attendance_id", filter=Q(present=True))
    )
    
    for stat in student_stats:
        attendance_pct = (stat["classes_present"] / stat["total_classes"] * 100) if stat["total_classes"] > 0 else 0
        if attendance_pct < 75.0:
            course_code = stat['session__timetable_slot__course__course_code']
            course_name = stat['session__timetable_slot__course__course_name']
            year = stat['session__timetable_slot__target_year']
            dept = stat['session__timetable_slot__target_department']
            section = stat['student__section']
            class_name = f"{course_code} - {course_name} ({year} {dept}-{section})"
            at_risk_students.append({
                "student_id": stat["student__student_id"],
                "roll_number": stat["student__roll_number"],
                "name": stat["student__full_name"],
                "class_group": class_name,
                "section": stat["student__section"],
                "attendance": attendance_pct
            })
            
    at_risk_students.sort(key=lambda x: (x["class_group"], x["attendance"]))

    response_data = {
        "insights": key_insights,
        "chart_data": chart_data,
        "at_risk_students": at_risk_students
    }

    return Response(response_data, status=status.HTTP_200_OK)



@api_view(['POST'])
def api_timetable_assign(request):
    """Assign a timetable slot to a faculty."""
    faculty_id = request.data.get('faculty_id')
    course_code = request.data.get('course_code')
    day_of_week = request.data.get('day_of_week')
    period_number = request.data.get('period_number')
    target_department = request.data.get('target_department')
    target_year = request.data.get('target_year')
    target_section = request.data.get('target_section')
    semester = request.data.get('semester', 'Unknown')

    if not all([faculty_id, course_code, day_of_week, period_number, target_department, target_year, target_section]):
        return Response({'error': 'Missing required fields'}, status=status.HTTP_400_BAD_REQUEST)

    try:
        faculty = Faculty.objects.get(employee_id=faculty_id)
        course = Course.objects.get(course_code=course_code)
        period = PeriodTime.objects.get(period_number=period_number)
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_404_NOT_FOUND)

    try:
        timetable = Timetable.objects.create(
            faculty=faculty,
            course=course,
            day_of_week=day_of_week,
            period=period,
            target_department=target_department,
            target_year=target_year,
            target_section=target_section,
            semester=semester
        )
        return Response({'success': True, 'timetable_id': timetable.id}, status=status.HTTP_201_CREATED)
    except Exception as e:
        return Response({'error': 'Could not create timetable mapping', 'detail': str(e)}, status=status.HTTP_400_BAD_REQUEST)


@api_view(['GET'])
def api_metadata(request):
    """Return faculties, courses, and periods for the admin dashboard dropdowns."""
    faculties = list(Faculty.objects.values('employee_id', 'full_name', 'department'))
    courses = list(Course.objects.values('course_code', 'course_name', 'department', 'year'))
    periods = list(PeriodTime.objects.values('period_number', 'start_time', 'end_time'))
    
    return Response({
        'faculties': faculties,
        'courses': courses,
        'periods': periods
    }, status=status.HTTP_200_OK)



@api_view(['GET'])
def api_admin_analytics(request):
    """Generates global analytics for the admin dashboard."""
    from django.db.models import Sum, Count
    
    sessions = AttendanceSession.objects.filter(status='Completed')
    
    agg = sessions.aggregate(
        total_sessions=Count('id'),
        total_present=Sum('present_count'),
        total_students=Sum('total_students'),
        total_processing_time=Sum('processing_time_seconds')
    )
    
    total_sessions = agg['total_sessions'] or 0
    total_present = agg['total_present'] or 0
    total_students = agg['total_students'] or 0
    processing_time = agg['total_processing_time'] or 0.0
    
    overall_attendance = (total_present / total_students * 100) if total_students > 0 else 0
    manual_time = total_present * 6 
    time_saved = manual_time - processing_time if (manual_time - processing_time) > 0 else 0
    
    # Department-wise analytics
    dept_stats = sessions.values('timetable_slot__target_department').annotate(
        dept_present=Sum('present_count'),
        dept_total=Sum('total_students')
    )
    
    department_metrics = []
    for stat in dept_stats:
        dept_name = stat['timetable_slot__target_department']
        d_present = stat['dept_present'] or 0
        d_total = stat['dept_total'] or 0
        pct = (d_present / d_total * 100) if d_total > 0 else 0
        department_metrics.append({
            'department': dept_name,
            'attendance_pct': round(pct, 1)
        })
        
    return Response({
        'overall_attendance': round(overall_attendance, 1),
        'total_sessions': total_sessions,
        'time_saved_seconds': time_saved,
        'department_metrics': department_metrics
    }, status=status.HTTP_200_OK)




def _mask_email(email: str) -> str:
    if '@' not in email:
        return email
    local, domain = email.split('@', 1)
    visible = local[:2] if len(local) > 2 else local[:1]
    return f"{visible}***@{domain}"


@api_view(['POST'])
@permission_classes([AllowAny])
def api_request_otp(request):
    employee_id = str(request.data.get('employee_id', '')).strip()
    try:
        faculty = Faculty.objects.get(employee_id=employee_id)
        user = faculty.user
        if not user:
            return Response({'error': 'No user account linked to this faculty'}, status=status.HTTP_400_BAD_REQUEST)
    except Faculty.DoesNotExist:
        return Response({'error': 'Faculty ID not found'}, status=status.HTTP_404_NOT_FOUND)

    recipient_email = (faculty.email or getattr(user, 'email', '') or '').strip()
    if not recipient_email:
        return Response(
            {'error': 'No email address configured for this faculty account'},
            status=status.HTTP_400_BAD_REQUEST,
        )

    otp = f"{random.randint(0, 999999):06d}"
    otp_record = PasswordResetOTP.objects.create(user=user, otp_code=otp)

    if settings.DEBUG:
        print(f"\n--- OTP REQUEST FOR {faculty.full_name} ({employee_id}) ---")
        print(f"YOUR OTP CODE IS: {otp}")
        print(f"----------------------------------------------------------\n")

    try:
        send_mail(
            subject='HSFAS Faculty Password Reset OTP',
            message=(
                f"Hi {faculty.full_name} ({faculty.employee_id}),\n\n"
                f"Your 6-digit password reset OTP is: {otp}\n\n"
                "This code expires in 10 minutes. If you did not request a password reset, please ignore this email."
            ),
            from_email=settings.DEFAULT_FROM_EMAIL,
            recipient_list=[recipient_email],
            fail_silently=False,
        )
    except Exception as exc:
        otp_record.delete()
        print(f"Error: Password reset email delivery failed for {recipient_email}: {exc}")
        return Response(
            {'error': 'Failed to send OTP email. Please try again later.'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    masked_email = _mask_email(recipient_email)
    return Response({
        'message': f'OTP sent successfully to {masked_email}.',
        'email': masked_email,
    })

@api_view(['POST'])
@permission_classes([AllowAny])
def api_verify_otp(request):
    employee_id = request.data.get('employee_id', '')
    otp_code = request.data.get('otp', '')
    new_password = request.data.get('new_password', '')
    
    try:
        faculty = Faculty.objects.get(employee_id=employee_id)
        user = faculty.user
    except Faculty.DoesNotExist:
        return Response({'error': 'Faculty not found'}, status=status.HTTP_404_NOT_FOUND)
        
    otp_record = PasswordResetOTP.objects.filter(user=user).order_by('-created_at').first()
    if not otp_record or not otp_record.is_valid() or otp_record.otp_code != otp_code:
        return Response({'error': 'Invalid or expired OTP'}, status=status.HTTP_400_BAD_REQUEST)
        
    if not new_password:
        return Response({'error': 'New password is required'}, status=status.HTTP_400_BAD_REQUEST)
        
    user.set_password(new_password)
    user.save()
    otp_record.delete()
    
    return Response({'message': 'Password reset successfully!'})

@api_view(['POST'])
@permission_classes([IsAuthenticated])
def api_change_password(request):
    """Allow logged-in users to change their password securely."""
    current_password = request.data.get('current_password')
    new_password = request.data.get('new_password')

    if not current_password or not new_password:
        return Response({'error': 'Both current and new passwords are required'}, status=status.HTTP_400_BAD_REQUEST)

    user = request.user
    if not user.check_password(current_password):
        return Response({'error': 'Incorrect current password'}, status=status.HTTP_400_BAD_REQUEST)

    user.set_password(new_password)
    user.save()
    return Response({'message': 'Password changed successfully'})



import csv
import io
import json
import os
import random
import uuid

from django.conf import settings
from django.core.mail import send_mail
from django.db import transaction
from django.db.models import Q
from django.http import FileResponse, Http404
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt
from rest_framework import status
from rest_framework.decorators import api_view, parser_classes, permission_classes
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response

from .async_tasks import enqueue_embedding_job
from .models import (
    EmailVerificationOTP,
    ExpectedStudent,
    FaceEmbedding,
    FaceEmbeddingQueue,
    RegistrationImage,
    Student,
    StudentRegistration,
)
from .registration_utils import (
    POSE_LABELS,
    REQUIRED_POSES,
    check_cross_photo_consistency,
    issue_registration_token,
    promote_registration_to_gallery,
    resolve_registration_email_from_token,
    save_pending_registration_images,
    validate_and_prepare_photo,
    verify_registration_token,
)

APPROVED_DEPARTMENTS = ['CSE']
APPROVED_YEARS = ['1', '2', '3', '4']
APPROVED_SECTIONS = ['A', 'B', 'C', 'D', 'E']


def _error_response(message: str, code: str, http_status: int):
    return Response({'error': message, 'code': code}, status=http_status)


def _normalize_email(raw_email: str) -> str:
    return str(raw_email or '').strip().lower()


def _is_valid_college_email(email: str) -> bool:
    domain = getattr(settings, 'ALLOWED_STUDENT_EMAIL_DOMAIN', '@student.hindustanuniv.ac.in').lower()
    at_idx = email.find('@')
    return at_idx > 0 and email.endswith(domain) and ' ' not in email


def _derive_roll_and_name(email: str):
    local_part = email.split('@')[0] if '@' in email else 'student'
    roll = ''.join(ch for ch in local_part.upper() if ch.isalnum())[:20] or 'STUDENT'
    if '.' in local_part:
        name = ' '.join(part.capitalize() for part in local_part.split('.') if part)
    else:
        name = f'Student {roll}'
    return roll, name


def _build_timeline(reg: StudentRegistration):
    if reg.status == 'REJECTED':
        return [
            {'id': 'email', 'title': 'Email & Details Verified', 'state': 'completed'},
            {'id': 'photos', 'title': '3 Photos Uploaded & Pre-Validated', 'state': 'completed'},
            {
                'id': 'review',
                'title': 'Changes Requested by Review Team',
                'subtitle': 'Use the resubmission link to retake all three photos.',
                'state': 'rejected',
            },
            {'id': 'queue', 'title': 'Face Profile Queued for Classroom Attendance', 'state': 'pending'},
        ]

    if reg.status in ('APPROVED', 'EMBEDDED', 'FAILED'):
        queue_state = (
            'completed' if reg.status == 'EMBEDDED'
            else ('rejected' if reg.status == 'FAILED' else 'current')
        )
        queue_title = (
            'Face Profile Active for Classroom Attendance'
            if reg.status == 'EMBEDDED'
            else ('Embedding Generation Needs Retry' if reg.status == 'FAILED' else 'Generating Face Embeddings in Background Queue')
        )
        return [
            {'id': 'email', 'title': 'Email & Details Verified', 'state': 'completed'},
            {'id': 'photos', 'title': '3 Photos Uploaded & Pre-Validated', 'state': 'completed'},
            {'id': 'review', 'title': 'Team Review Approved', 'state': 'completed'},
            {'id': 'queue', 'title': queue_title, 'state': queue_state},
        ]

    return [
        {'id': 'email', 'title': 'Email & Details Verified', 'state': 'completed'},
        {'id': 'photos', 'title': '3 Photos Uploaded & Pre-Validated', 'state': 'completed'},
        {
            'id': 'review',
            'title': 'Team Review in Progress',
            'subtitle': 'You will be notified by email once reviewed.',
            'state': 'current',
        },
        {'id': 'queue', 'title': 'Face Profile Queued for Classroom Attendance', 'state': 'pending'},
    ]


def build_registration_status_payload(reg: StudentRegistration, request) -> dict:
    images_by_pose = {img.pose_label: img for img in reg.images.all()}
    photos = []
    validated_count = 0
    for pose in REQUIRED_POSES:
        img = images_by_pose.get(pose)
        if not img:
            continue
        if img.validated:
            validated_count += 1
        preview_url = request.build_absolute_uri(f"/api/register/photo/{img.id}/")
        photos.append({
            'pose': pose,
            'label': POSE_LABELS.get(pose, pose.title()),
            'previewUrl': preview_url,
            'validated': bool(img.validated),
        })

    return {
        'registrationId': f"REG-{reg.id:04d}",
        'status': reg.status,
        'submittedAt': reg.submitted_at.isoformat(),
        'student': {
            'rollNumber': reg.roll_number,
            'fullName': reg.full_name,
            'department': reg.department,
            'year': reg.year,
            'section': reg.section,
            'email': reg.email,
        },
        'precheckSummary': {
            'passed': validated_count == len(REQUIRED_POSES),
            'message': f"AI Pre-Checks Passed ({validated_count}/3 Sharp & Same-Person Verified)",
            'validatedCount': validated_count,
            'totalCount': len(REQUIRED_POSES),
        },
        'photos': photos,
        'timeline': _build_timeline(reg),
        'rejectionReason': reg.rejection_reason,
        'resubmitToken': str(reg.resubmit_token) if reg.status == 'REJECTED' and reg.resubmit_token else None,
    }


def _check_already_registered(email: str) -> bool:
    if Student.objects.filter(email__iexact=email).filter(embeddings__isnull=False).exists():
        return True
    if StudentRegistration.objects.filter(email__iexact=email).exclude(status='REJECTED').exists():
        return True
    return False


# --- PUBLIC STUDENT REGISTRATION ENDPOINTS ---

@csrf_exempt
@api_view(['POST'])
@permission_classes([AllowAny])
def api_register_request_otp(request):
    email = _normalize_email(request.data.get('email', ''))
    if not _is_valid_college_email(email):
        domain = getattr(settings, 'ALLOWED_STUDENT_EMAIL_DOMAIN', '@student.hindustanuniv.ac.in')
        return _error_response(
            f"Only official {domain} email addresses are allowed.",
            'INVALID_DOMAIN',
            status.HTTP_400_BAD_REQUEST,
        )

    if _check_already_registered(email):
        return _error_response(
            "You've already registered. Please log in.",
            'ALREADY_REGISTERED',
            status.HTTP_409_CONFLICT,
        )

    # Enforce master roster only once ExpectedStudent records have been imported
    if ExpectedStudent.objects.exists():
        if not ExpectedStudent.objects.filter(email__iexact=email).exists():
            return _error_response(
                'Email not found in CSE Master Roster.',
                'NOT_IN_ROSTER',
                status.HTTP_404_NOT_FOUND,
            )

    EmailVerificationOTP.objects.filter(email__iexact=email, is_used=False).update(is_used=True)
    otp_code = f"{random.randint(0, 999999):06d}"
    otp_record = EmailVerificationOTP.objects.create(email=email, otp_code=otp_code)
    expires_at = otp_record.created_at + timezone.timedelta(seconds=600)

    print(f"\n--- STUDENT REGISTRATION OTP FOR {email} ---")
    print(f"OTP CODE: {otp_code}")
    print("---------------------------------------------\n")

    try:
        send_mail(
            subject='HSFAS Student Registration Verification Code',
            message=(
                f"Your 6-digit HSFAS verification code is: {otp_code}\n\n"
                "This code expires in 10 minutes. Do not share it with anyone."
            ),
            from_email=settings.DEFAULT_FROM_EMAIL,
            recipient_list=[email],
            fail_silently=False,
        )
    except Exception as exc:
        print(f"Warning: Email delivery failed for {email}: {exc}")

    return Response(
        {
            'email': email,
            'expiresInSeconds': 600,
            'expiresAt': expires_at.isoformat(),
            'message': 'Verification code sent to your college email.',
        },
        status=status.HTTP_200_OK,
    )


@csrf_exempt
@api_view(['POST'])
@permission_classes([AllowAny])
def api_register_verify_otp(request):
    email = _normalize_email(request.data.get('email', ''))
    otp_code = str(request.data.get('otp', '')).strip()

    if not email or not otp_code:
        return _error_response('Email and OTP are required.', 'VALIDATION_FAILED', status.HTTP_400_BAD_REQUEST)

    otp_record = EmailVerificationOTP.objects.filter(email__iexact=email).order_by('-created_at').first()
    if not otp_record or otp_record.is_used:
        return _error_response(
            'No active verification code found. Please request a new code.',
            'INVALID_OTP',
            status.HTTP_400_BAD_REQUEST,
        )

    if otp_record.attempts >= 5:
        return _error_response(
            'Maximum verification attempts exceeded. Please request a new OTP.',
            'OTP_LOCKED',
            status.HTTP_429_TOO_MANY_REQUESTS,
        )

    if (timezone.now() - otp_record.created_at).total_seconds() >= 600:
        return _error_response(
            'Verification code has expired. Please request a new OTP.',
            'OTP_EXPIRED',
            status.HTTP_400_BAD_REQUEST,
        )

    if otp_record.otp_code != otp_code:
        otp_record.attempts += 1
        otp_record.save(update_fields=['attempts'])
        if otp_record.attempts >= 5:
            return _error_response(
                'Maximum verification attempts exceeded. Please request a new OTP.',
                'OTP_LOCKED',
                status.HTTP_429_TOO_MANY_REQUESTS,
            )
        return _error_response('Invalid verification code. Please try again.', 'INVALID_OTP', status.HTTP_400_BAD_REQUEST)

    otp_record.is_used = True
    otp_record.save(update_fields=['is_used'])

    reg_token = issue_registration_token(email)
    expires_at = timezone.now() + timezone.timedelta(seconds=3600)

    return Response(
        {
            'verified': True,
            'email': email,
            'registrationToken': reg_token,
            'expiresAt': expires_at.isoformat(),
        },
        status=status.HTTP_200_OK,
    )


@api_view(['GET'])
@permission_classes([AllowAny])
def api_register_roster(request):
    token = request.headers.get('X-Registration-Token', '')
    email = verify_registration_token(token)
    if not email:
        return _error_response(
            'Your verification session has expired. Please verify your email again.',
            'INVALID_TOKEN',
            status.HTTP_401_UNAUTHORIZED,
        )

    expected = ExpectedStudent.objects.filter(email__iexact=email).first()
    if expected:
        student_payload = {
            'rollNumber': expected.roll_number,
            'fullName': expected.full_name,
            'department': expected.department,
            'year': expected.year,
            'section': expected.section,
            'email': expected.email,
        }
        approved_options = {
            'fullNames': [expected.full_name],
            'departments': [expected.department] if expected.department in APPROVED_DEPARTMENTS else APPROVED_DEPARTMENTS,
            'years': APPROVED_YEARS,
            'sections': APPROVED_SECTIONS,
            'allowCustomName': False,
        }
        return Response({'student': student_payload, 'approvedOptions': approved_options}, status=status.HTTP_200_OK)

    if ExpectedStudent.objects.exists():
        return _error_response('Student record not found in CSE Master Roster.', 'NOT_IN_ROSTER', status.HTTP_404_NOT_FOUND)

    # Fallback when Master Roster CSV has not been imported yet
    existing_student = Student.objects.filter(email__iexact=email).first()
    roll_number, derived_name = _derive_roll_and_name(email)
    if existing_student:
        student_payload = {
            'rollNumber': existing_student.roll_number,
            'fullName': existing_student.full_name,
            'department': existing_student.department or 'CSE',
            'year': str(existing_student.year or '3'),
            'section': str(existing_student.section or 'A'),
            'email': email,
        }
        full_names = [existing_student.full_name]
    else:
        student_payload = {
            'rollNumber': roll_number,
            'fullName': derived_name,
            'department': 'CSE',
            'year': '3',
            'section': 'A',
            'email': email,
        }
        full_names = [derived_name]

    approved_options = {
        'fullNames': full_names,
        'departments': APPROVED_DEPARTMENTS,
        'years': APPROVED_YEARS,
        'sections': APPROVED_SECTIONS,
        'allowCustomName': existing_student is None,
    }
    return Response({'student': student_payload, 'approvedOptions': approved_options}, status=status.HTTP_200_OK)


@csrf_exempt
@api_view(['POST'])
@permission_classes([AllowAny])
@parser_classes([MultiPartParser, FormParser])
def api_register_validate_photo(request):
    token = request.headers.get('X-Registration-Token', '')
    email, _ = resolve_registration_email_from_token(token)
    if not email:
        return _error_response('Invalid or expired registration token.', 'INVALID_TOKEN', status.HTTP_401_UNAUTHORIZED)

    pose = str(request.data.get('pose', '')).strip().lower()
    image_file = request.FILES.get('image')
    if pose not in REQUIRED_POSES or not image_file:
        return _error_response('Valid pose (front, left, right) and image file are required.', 'VALIDATION_FAILED', status.HTTP_400_BAD_REQUEST)

    result = validate_and_prepare_photo(image_file, pose, exclude_email=email)
    public_payload = {k: v for k, v in result.items() if not k.startswith('_')}
    return Response(public_payload, status=status.HTTP_200_OK)


@csrf_exempt
@api_view(['POST'])
@permission_classes([AllowAny])
@parser_classes([MultiPartParser, FormParser])
def api_register_validate_consistency(request):
    token = request.headers.get('X-Registration-Token', '')
    email, _ = resolve_registration_email_from_token(token)
    if not email:
        return _error_response('Invalid or expired registration token.', 'INVALID_TOKEN', status.HTTP_401_UNAUTHORIZED)

    files_by_pose = {pose: request.FILES.get(pose) for pose in REQUIRED_POSES}
    if not all(files_by_pose.values()):
        return _error_response('All three photos (front, left, right) are required.', 'VALIDATION_FAILED', status.HTTP_400_BAD_REQUEST)

    consistency_res, _ = check_cross_photo_consistency(files_by_pose, exclude_email=email)
    return Response(consistency_res, status=status.HTTP_200_OK)


@csrf_exempt
@api_view(['POST'])
@permission_classes([AllowAny])
@parser_classes([MultiPartParser, FormParser])
def api_register_submit(request):
    token = request.headers.get('X-Registration-Token', '')
    email = verify_registration_token(token)
    if not email:
        return _error_response('Invalid or expired registration token.', 'INVALID_TOKEN', status.HTTP_401_UNAUTHORIZED)

    if _check_already_registered(email):
        return _error_response("You've already registered. Please log in.", 'ALREADY_REGISTERED', status.HTTP_409_CONFLICT)

    raw_details = request.data.get('details', '{}')
    try:
        details = json.loads(raw_details) if isinstance(raw_details, str) else dict(raw_details)
    except Exception:
        return _error_response('Invalid student details payload.', 'VALIDATION_FAILED', status.HTTP_400_BAD_REQUEST)

    expected = ExpectedStudent.objects.filter(email__iexact=email).first()
    if expected:
        roll_number = expected.roll_number
        submitted_name = str(details.get('fullName', expected.full_name)).strip()
        full_name = expected.full_name if submitted_name != expected.full_name else submitted_name
        department = expected.department
    else:
        if ExpectedStudent.objects.exists():
            return _error_response('Student not found in Master Roster.', 'NOT_IN_ROSTER', status.HTTP_404_NOT_FOUND)
        derived_roll, derived_name = _derive_roll_and_name(email)
        roll_number = derived_roll
        full_name = str(details.get('fullName') or derived_name).strip()[:100]
        department = str(details.get('department') or 'CSE').strip()

    year = str(details.get('year', '')).strip()
    section = str(details.get('section', '')).strip()
    if department not in APPROVED_DEPARTMENTS or year not in APPROVED_YEARS or section not in APPROVED_SECTIONS:
        return _error_response(
            'Department, Year, or Section is invalid.',
            'VALIDATION_FAILED',
            status.HTTP_400_BAD_REQUEST,
        )

    files_by_pose = {pose: request.FILES.get(pose) for pose in REQUIRED_POSES}
    if not all(files_by_pose.values()):
        return _error_response('All three photos (front, left, right) are required.', 'VALIDATION_FAILED', status.HTTP_400_BAD_REQUEST)

    consistency_res, prepared_by_pose = check_cross_photo_consistency(files_by_pose, exclude_email=email)
    if not consistency_res['consistent']:
        return _error_response(consistency_res['message'], 'VALIDATION_FAILED', status.HTTP_400_BAD_REQUEST)

    with transaction.atomic():
        saved_paths = save_pending_registration_images(roll_number, year, section, prepared_by_pose)
        reg, _ = StudentRegistration.objects.update_or_create(
            email=email,
            defaults={
                'roll_number': roll_number,
                'full_name': full_name,
                'department': department,
                'year': year,
                'section': section,
                'email_verified': True,
                'status': 'PENDING_REVIEW',
                'rejection_reason': None,
                'rejected_at': None,
                'resubmit_token': None,
                'resubmit_token_used': False,
                'submitted_at': timezone.now(),
            },
        )
        reg.images.all().delete()
        for pose in REQUIRED_POSES:
            prep = prepared_by_pose[pose]
            RegistrationImage.objects.create(
                registration=reg,
                pose_label=pose,
                file_path=saved_paths[pose],
                blur_score=prep.get('_blur_score', 0.0),
                face_width=prep.get('_face_width', 0),
                similarity_to_primary=prep.get('_similarity'),
                validated=True,
            )

    return Response(build_registration_status_payload(reg, request), status=status.HTTP_201_CREATED)


@api_view(['GET'])
@permission_classes([AllowAny])
def api_register_status(request):
    token = request.headers.get('X-Registration-Token', '')
    email, reg_from_resubmit = resolve_registration_email_from_token(token)
    if not email:
        return _error_response('Invalid or expired registration token.', 'INVALID_TOKEN', status.HTTP_401_UNAUTHORIZED)

    reg = reg_from_resubmit or StudentRegistration.objects.filter(email__iexact=email).first()
    if not reg:
        return _error_response('No registration submission found for this account.', 'NOT_IN_ROSTER', status.HTTP_404_NOT_FOUND)

    payload = build_registration_status_payload(reg, request)
    payload['registrationToken'] = issue_registration_token(reg.email)
    return Response(payload, status=status.HTTP_200_OK)


@csrf_exempt
@api_view(['GET', 'POST'])
@permission_classes([AllowAny])
@parser_classes([MultiPartParser, FormParser])
def api_register_resubmit(request, token):
    try:
        parsed_uuid = uuid.UUID(str(token).strip())
    except ValueError:
        return _error_response('Invalid resubmission token.', 'INVALID_TOKEN', status.HTTP_401_UNAUTHORIZED)

    reg = StudentRegistration.objects.filter(resubmit_token=parsed_uuid).first()
    if not reg:
        return _error_response('Resubmission link was not found.', 'INVALID_TOKEN', status.HTTP_404_NOT_FOUND)
    if reg.resubmit_token_used or reg.status != 'REJECTED':
        return _error_response('This resubmission link has already been used or expired.', 'INVALID_TOKEN', status.HTTP_401_UNAUTHORIZED)

    if request.method == 'GET':
        return Response(
            {
                'token': str(reg.resubmit_token),
                'registrationId': f"REG-{reg.id:04d}",
                'student': {
                    'rollNumber': reg.roll_number,
                    'fullName': reg.full_name,
                    'department': reg.department,
                    'year': reg.year,
                    'section': reg.section,
                    'email': reg.email,
                },
                'rejectionReason': reg.rejection_reason or 'Photos did not meet verification guidelines.',
                'rejectedAt': (reg.rejected_at or reg.updated_at).isoformat(),
                'requiredPoses': list(REQUIRED_POSES),
            },
            status=status.HTTP_200_OK,
        )

    files_by_pose = {pose: request.FILES.get(pose) for pose in REQUIRED_POSES}
    if not all(files_by_pose.values()):
        return _error_response('All three replacement photos (front, left, right) are required.', 'VALIDATION_FAILED', status.HTTP_400_BAD_REQUEST)

    consistency_res, prepared_by_pose = check_cross_photo_consistency(files_by_pose, exclude_email=reg.email)
    if not consistency_res['consistent']:
        return _error_response(consistency_res['message'], 'VALIDATION_FAILED', status.HTTP_400_BAD_REQUEST)

    with transaction.atomic():
        saved_paths = save_pending_registration_images(reg.roll_number, reg.year, reg.section, prepared_by_pose)
        reg.status = 'PENDING_REVIEW'
        reg.rejection_reason = None
        reg.rejected_at = None
        reg.resubmit_token_used = True
        reg.submitted_at = timezone.now()
        reg.save()

        reg.images.all().delete()
        for pose in REQUIRED_POSES:
            prep = prepared_by_pose[pose]
            RegistrationImage.objects.create(
                registration=reg,
                pose_label=pose,
                file_path=saved_paths[pose],
                blur_score=prep.get('_blur_score', 0.0),
                face_width=prep.get('_face_width', 0),
                similarity_to_primary=prep.get('_similarity'),
                validated=True,
            )

    payload = build_registration_status_payload(reg, request)
    payload['registrationToken'] = issue_registration_token(reg.email)
    return Response(payload, status=status.HTTP_200_OK)


@api_view(['GET'])
@permission_classes([AllowAny])
def api_register_photo_serve(request, image_id):
    """Serve stored registration image seamlessly whether in pending/ or gallery/."""
    img = RegistrationImage.objects.filter(id=image_id).first()
    if not img:
        raise Http404('Image not found')
    abs_path = os.path.join(str(settings.BASE_DIR), img.file_path)
    if not os.path.isfile(abs_path):
        raise Http404('Image file missing on disk')
    return FileResponse(open(abs_path, 'rb'), content_type='image/jpeg')


# --- ADMIN / TEAM VERIFICATION ENDPOINTS ---

def _require_admin(request):
    faculty = getattr(request.user, 'faculty', None)
    return bool(faculty and faculty.is_admin)


@api_view(['GET'])
@permission_classes([IsAuthenticated])
def api_admin_registrations(request):
    if not _require_admin(request):
        return Response({'error': 'Admin access required'}, status=status.HTTP_403_FORBIDDEN)

    status_filter = request.query_params.get('status', 'PENDING_REVIEW')
    year_filter = request.query_params.get('year', '')
    section_filter = request.query_params.get('section', '')
    query = request.query_params.get('q', '').strip()

    qs = StudentRegistration.objects.prefetch_related('images').select_related('reviewed_by').order_by('submitted_at')
    if status_filter and status_filter != 'ALL':
        qs = qs.filter(status=status_filter)
    if year_filter:
        qs = qs.filter(year=year_filter)
    if section_filter:
        qs = qs.filter(section=section_filter)
    if query:
        qs = qs.filter(
            Q(roll_number__icontains=query)
            | Q(full_name__icontains=query)
            | Q(email__icontains=query)
        )

    items = []
    for reg in qs[:100]:
        imgs = []
        for pose in REQUIRED_POSES:
            img = next((i for i in reg.images.all() if i.pose_label == pose), None)
            if img:
                imgs.append({
                    'id': img.id,
                    'pose': img.pose_label,
                    'label': POSE_LABELS.get(img.pose_label, img.pose_label),
                    'previewUrl': request.build_absolute_uri(f"/api/register/photo/{img.id}/"),
                    'blurScore': img.blur_score,
                    'faceWidth': img.face_width,
                    'similarityToPrimary': img.similarity_to_primary,
                })
        in_roster = ExpectedStudent.objects.filter(email__iexact=reg.email).exists()
        items.append({
            'id': reg.id,
            'registrationId': f"REG-{reg.id:04d}",
            'rollNumber': reg.roll_number,
            'fullName': reg.full_name,
            'department': reg.department,
            'year': reg.year,
            'section': reg.section,
            'email': reg.email,
            'status': reg.status,
            'submittedAt': reg.submitted_at.isoformat(),
            'rejectionReason': reg.rejection_reason,
            'duplicateFaceWarning': reg.duplicate_face_warning,
            'inMasterRoster': in_roster,
            'reviewedBy': reg.reviewed_by.full_name if reg.reviewed_by else None,
            'photos': imgs,
        })

    counts = {
        'pending': StudentRegistration.objects.filter(status='PENDING_REVIEW').count(),
        'approved': StudentRegistration.objects.filter(status='APPROVED').count(),
        'embedded': StudentRegistration.objects.filter(status='EMBEDDED').count(),
        'rejected': StudentRegistration.objects.filter(status='REJECTED').count(),
        'failed': StudentRegistration.objects.filter(status='FAILED').count(),
    }

    return Response({'counts': counts, 'results': items}, status=status.HTTP_200_OK)


@api_view(['POST'])
@permission_classes([IsAuthenticated])
def api_admin_registration_approve(request, reg_id):
    if not _require_admin(request):
        return Response({'error': 'Admin access required'}, status=status.HTTP_403_FORBIDDEN)

    reg = StudentRegistration.objects.prefetch_related('images').filter(id=reg_id).first()
    if not reg:
        return Response({'error': 'Registration not found'}, status=status.HTTP_404_NOT_FOUND)

    with transaction.atomic():
        promote_registration_to_gallery(reg)
        student, _ = Student.objects.update_or_create(
            roll_number=reg.roll_number,
            defaults={
                'full_name': reg.full_name,
                'department': reg.department,
                'year': reg.year,
                'section': reg.section,
                'email': reg.email,
                'user_id': reg.roll_number,
            },
        )
        ExpectedStudent.objects.filter(email__iexact=reg.email).update(is_registered=True)

        reg.status = 'APPROVED'
        reg.rejection_reason = None
        reg.reviewed_by = request.user.faculty
        reg.reviewed_at = timezone.now()
        reg.save()

        FaceEmbeddingQueue.objects.filter(student=student, status='PENDING').update(status='COMPLETED')
        job = FaceEmbeddingQueue.objects.create(
            student=student,
            registration=reg,
            status='PENDING',
        )
        transaction.on_commit(lambda jid=job.id: enqueue_embedding_job(jid))

    try:
        send_mail(
            subject='HSFAS Registration Approved',
            message=(
                f"Hi {reg.full_name} ({reg.roll_number}),\n\n"
                "Your student face registration photos have been approved by the review team "
                "and queued for embedding generation."
            ),
            from_email=settings.DEFAULT_FROM_EMAIL,
            recipient_list=[reg.email],
            fail_silently=True,
        )
    except Exception:
        pass

    return Response(
        {'approved': True, 'registrationId': f"REG-{reg.id:04d}", 'queueJobId': job.id, 'status': reg.status},
        status=status.HTTP_200_OK,
    )


@api_view(['POST'])
@permission_classes([IsAuthenticated])
def api_admin_registration_reject(request, reg_id):
    if not _require_admin(request):
        return Response({'error': 'Admin access required'}, status=status.HTTP_403_FORBIDDEN)

    reg = StudentRegistration.objects.filter(id=reg_id).first()
    if not reg:
        return Response({'error': 'Registration not found'}, status=status.HTTP_404_NOT_FOUND)

    reason = str(request.data.get('reason', '')).strip()
    if not reason:
        return Response({'error': 'A rejection reason is required.'}, status=status.HTTP_400_BAD_REQUEST)

    reg.status = 'REJECTED'
    reg.rejection_reason = reason
    reg.rejected_at = timezone.now()
    reg.resubmit_token = uuid.uuid4()
    reg.resubmit_token_used = False
    reg.reviewed_by = request.user.faculty
    reg.reviewed_at = timezone.now()
    reg.save()

    portal_url = getattr(settings, 'STUDENT_PORTAL_URL', 'http://localhost:3000').rstrip('/')
    resubmit_link = f"{portal_url}/register/resubmit/{reg.resubmit_token}"

    print(f"\n--- REJECTION NOTICE FOR {reg.roll_number} ({reg.email}) ---")
    print(f"Reason: {reason}")
    print(f"Resubmit Link: {resubmit_link}")
    print("-----------------------------------------------------------\n")

    try:
        send_mail(
            subject='HSFAS Registration Action Required: Please Retake Photos',
            message=(
                f"Hi {reg.full_name} ({reg.roll_number}),\n\n"
                f"Your registration photos were rejected for the following reason:\n{reason}\n\n"
                f"Please retake all three photos using this link (no OTP needed):\n{resubmit_link}\n"
            ),
            from_email=settings.DEFAULT_FROM_EMAIL,
            recipient_list=[reg.email],
            fail_silently=True,
        )
    except Exception:
        pass

    return Response(
        {
            'rejected': True,
            'registrationId': f"REG-{reg.id:04d}",
            'resubmitLink': resubmit_link,
            'status': reg.status,
        },
        status=status.HTTP_200_OK,
    )


@api_view(['POST'])
@permission_classes([IsAuthenticated])
@parser_classes([MultiPartParser, FormParser])
def api_admin_roster_import(request):
    if not _require_admin(request):
        return Response({'error': 'Admin access required'}, status=status.HTTP_403_FORBIDDEN)

    csv_file = request.FILES.get('file')
    if not csv_file:
        return Response({'error': 'CSV file is required (field "file")'}, status=status.HTTP_400_BAD_REQUEST)

    try:
        decoded = csv_file.read().decode('utf-8-sig')
        reader = csv.DictReader(io.StringIO(decoded))
    except Exception as exc:
        return Response({'error': f'Unable to parse CSV: {exc}'}, status=status.HTTP_400_BAD_REQUEST)

    created_count = 0
    updated_count = 0
    for row in reader:
        roll = str(row.get('roll_number', '')).strip().upper()
        name = str(row.get('full_name', '')).strip()
        email = _normalize_email(row.get('email', ''))
        dept = str(row.get('department', 'CSE')).strip().upper() or 'CSE'
        year = str(row.get('year', '')).strip()
        sec = str(row.get('section', '')).strip().upper()
        if not all([roll, name, email, year, sec]):
            continue
        _, created = ExpectedStudent.objects.update_or_create(
            roll_number=roll,
            defaults={
                'full_name': name,
                'email': email,
                'department': dept,
                'year': year,
                'section': sec,
            },
        )
        if created:
            created_count += 1
        else:
            updated_count += 1

    return Response(
        {'created': created_count, 'updated': updated_count, 'total': ExpectedStudent.objects.count()},
        status=status.HTTP_200_OK,
    )

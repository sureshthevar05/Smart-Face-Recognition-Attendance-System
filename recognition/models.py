from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone

class Student(models.Model):
    student_id = models.AutoField(primary_key=True)
    roll_number = models.CharField(max_length=20, unique=True)
    full_name = models.CharField(max_length=100)
    department = models.CharField(max_length=100)
    year = models.CharField(max_length=20)
    section = models.CharField(max_length=10)
    email = models.EmailField(unique=True)
    user_id = models.CharField(max_length=50, unique=True)

    class Meta:
        indexes = [
            models.Index(fields=['department', 'year', 'section']),
        ]

    def __str__(self):
        return self.full_name

class FaceEmbedding(models.Model):
    embedding_id = models.AutoField(primary_key=True)
    student = models.ForeignKey(Student, on_delete=models.CASCADE, related_name="embeddings")
    embedding_vector = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.student.full_name} Embedding"

class FaceEmbeddingQueue(models.Model):
    STATUS = (
        ("PENDING", "Pending"),
        ("PROCESSING", "Processing"),
        ("COMPLETED", "Completed"),
        ("FAILED", "Failed"),
    )
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    registration = models.ForeignKey(
        'StudentRegistration',
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name='embedding_jobs',
    )
    image = models.ImageField(upload_to="face_queue/", null=True, blank=True)
    status = models.CharField(max_length=20, choices=STATUS, default="PENDING", db_index=True)
    error_message = models.TextField(null=True, blank=True)
    attempts = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.student.roll_number} - {self.status}"


# --- PHASE 2 MODELS ---

class Course(models.Model):
    course_code = models.CharField(max_length=20, unique=True)
    course_name = models.CharField(max_length=200)
    department = models.CharField(max_length=100)
    year = models.CharField(max_length=20)

    def __str__(self):
        return f"{self.course_code} - {self.course_name}"


class Faculty(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE, null=True, blank=True)
    employee_id = models.CharField(max_length=50, unique=True)
    full_name = models.CharField(max_length=100)
    designation = models.CharField(max_length=100, null=True, blank=True)
    department = models.CharField(max_length=100)
    email = models.EmailField(unique=True)
    gender = models.CharField(max_length=10, null=True, blank=True)
    is_admin = models.BooleanField(default=False)

    def save(self, *args, **kwargs):
        if not self.user:
            user, created = User.objects.get_or_create(username=self.employee_id)
            if created:
                user.set_password(self.employee_id)
                user.email = self.email
                parts = self.full_name.split(" ", 1)
                if parts:
                    user.first_name = parts[0]
                    if len(parts) > 1:
                        user.last_name = parts[1]
                user.save()
            self.user = user
        super().save(*args, **kwargs)

    def __str__(self):
        return self.full_name


class PeriodTime(models.Model):
    period_number = models.IntegerField(unique=True)
    start_time = models.TimeField()
    end_time = models.TimeField()

    def __str__(self):
        return f"Period {self.period_number} ({self.start_time.strftime('%I:%M %p')} - {self.end_time.strftime('%I:%M %p')})"
    
    class Meta:
        ordering = ['period_number']


class Timetable(models.Model):
    DAY_CHOICES = (
        ('Monday', 'Monday'),
        ('Tuesday', 'Tuesday'),
        ('Wednesday', 'Wednesday'),
        ('Thursday', 'Thursday'),
        ('Friday', 'Friday'),
        ('Saturday', 'Saturday'),
        ('Sunday', 'Sunday'),
    )
    faculty = models.ForeignKey(Faculty, on_delete=models.CASCADE)
    course = models.ForeignKey(Course, on_delete=models.CASCADE)
    day_of_week = models.CharField(max_length=15, choices=DAY_CHOICES)
    period = models.ForeignKey(PeriodTime, on_delete=models.CASCADE)
    target_department = models.CharField(max_length=100)
    target_year = models.CharField(max_length=20)
    target_section = models.CharField(max_length=10)
    semester = models.CharField(max_length=50) # e.g., "Even 2025"

    class Meta:
        unique_together = ('faculty', 'day_of_week', 'period', 'semester')

    def __str__(self):
        return f"{self.faculty.full_name} - {self.day_of_week} P{self.period.period_number} ({self.course.course_code})"


class AttendanceSession(models.Model):
    STATUS_CHOICES = (
        ('Pending', 'Pending'),
        ('Processing', 'Processing'),
        ('Completed', 'Completed'),
        ('Failed', 'Failed'),
    )
    timetable_slot = models.ForeignKey(Timetable, on_delete=models.CASCADE)
    date = models.DateField()
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='Pending')
    total_students = models.IntegerField(default=0)
    present_count = models.IntegerField(default=0)
    absent_count = models.IntegerField(default=0)
    unknown_count = models.IntegerField(default=0)
    processing_time_seconds = models.FloatField(default=0.0)
    error_message = models.TextField(null=True, blank=True)
    pending_review_data = models.TextField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('timetable_slot', 'date')

    def __str__(self):
        return f"{self.timetable_slot.course.course_code} - {self.date}"


class Attendance(models.Model):
    attendance_id = models.AutoField(primary_key=True)
    session = models.ForeignKey(AttendanceSession, on_delete=models.CASCADE, null=True, blank=True)
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    present = models.BooleanField(default=False)
    similarity = models.FloatField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        session_info = self.session.date if self.session else "No Session"
        return f"{self.student.roll_number} - {session_info} - {'P' if self.present else 'A'}"


class SessionImage(models.Model):
    session = models.ForeignKey(AttendanceSession, on_delete=models.CASCADE, related_name='images')
    image_url = models.CharField(max_length=500)
    is_synced_to_drive = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Image for {self.session}"

class PasswordResetOTP(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    otp_code = models.CharField(max_length=6)
    created_at = models.DateTimeField(auto_now_add=True)

    def is_valid(self):
        return (timezone.now() - self.created_at).total_seconds() < 600


# --- SELF-REGISTRATION & ONBOARDING MODELS ---

import uuid


class ExpectedStudent(models.Model):
    """Master CSE department roster imported from official student records."""
    roll_number = models.CharField(max_length=20, unique=True)
    full_name = models.CharField(max_length=100)
    email = models.EmailField(unique=True)
    department = models.CharField(max_length=100, default='CSE')
    year = models.CharField(max_length=20)
    section = models.CharField(max_length=10)
    is_registered = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            models.Index(fields=['department', 'year', 'section']),
        ]

    def __str__(self):
        return f"{self.roll_number} - {self.full_name}"


class EmailVerificationOTP(models.Model):
    """Stores 6-digit email OTP codes with brute-force attempt tracking."""
    email = models.EmailField(db_index=True)
    otp_code = models.CharField(max_length=6)
    attempts = models.IntegerField(default=0)
    is_used = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    def is_valid(self):
        return (
            not self.is_used
            and self.attempts < 5
            and (timezone.now() - self.created_at).total_seconds() < 600
        )

    def __str__(self):
        return f"OTP for {self.email}"


class StudentRegistration(models.Model):
    """Staging record for student self-registration prior to embedding generation."""
    STATUS_CHOICES = (
        ('PENDING_REVIEW', 'Pending Review'),
        ('APPROVED', 'Approved'),
        ('REJECTED', 'Rejected'),
        ('EMBEDDED', 'Embedded'),
        ('FAILED', 'Failed'),
    )
    roll_number = models.CharField(max_length=20, unique=True)
    full_name = models.CharField(max_length=100)
    email = models.EmailField(unique=True)
    department = models.CharField(max_length=100, default='CSE')
    year = models.CharField(max_length=20)
    section = models.CharField(max_length=10)
    email_verified = models.BooleanField(default=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='PENDING_REVIEW', db_index=True)
    rejection_reason = models.TextField(null=True, blank=True)
    rejected_at = models.DateTimeField(null=True, blank=True)
    resubmit_token = models.UUIDField(null=True, blank=True, unique=True)
    resubmit_token_used = models.BooleanField(default=False)
    reviewed_by = models.ForeignKey(
        Faculty,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='reviewed_registrations',
    )
    reviewed_at = models.DateTimeField(null=True, blank=True)
    duplicate_face_warning = models.TextField(null=True, blank=True)
    submitted_at = models.DateTimeField(default=timezone.now)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=['status', 'department', 'year', 'section']),
        ]

    def __str__(self):
        return f"{self.roll_number} ({self.status})"


class RegistrationImage(models.Model):
    """Tracks each validated pose image (front, left, right) for a registration."""
    POSE_CHOICES = (
        ('front', 'Front'),
        ('left', 'Slight Left'),
        ('right', 'Slight Right'),
    )
    registration = models.ForeignKey(
        StudentRegistration,
        on_delete=models.CASCADE,
        related_name='images',
    )
    pose_label = models.CharField(max_length=10, choices=POSE_CHOICES)
    file_path = models.CharField(max_length=500)
    blur_score = models.FloatField(default=0.0)
    face_width = models.IntegerField(default=0)
    similarity_to_primary = models.FloatField(null=True, blank=True)
    validated = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('registration', 'pose_label')

    def __str__(self):
        return f"{self.registration.roll_number} - {self.pose_label}"


from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone


class Student(models.Model):

    student_id = models.AutoField(primary_key=True)

    roll_number = models.CharField(
        max_length=20,
        unique=True
    )

    full_name = models.CharField(
        max_length=100
    )

    department = models.CharField(
        max_length=100
    )

    year = models.CharField(
        max_length=20
    )

    section = models.CharField(
        max_length=10
    )

    email = models.EmailField(
        unique=True
    )

    user_id = models.CharField(
        max_length=50,
        unique=True
    )


    def __str__(self):
        return self.full_name



class FaceEmbedding(models.Model):

    embedding_id = models.AutoField(
        primary_key=True
    )

    student = models.ForeignKey(
        Student,
        on_delete=models.CASCADE,
        related_name="embeddings"
    )

    embedding_vector = models.TextField()

    created_at = models.DateTimeField(
        auto_now_add=True
    )


    def __str__(self):
        return f"{self.student.full_name} Embedding"




class FaceEmbeddingQueue(models.Model):

    STATUS = (
        ("PENDING", "Pending"),
        ("PROCESSING", "Processing"),
        ("COMPLETED", "Completed"),
        ("FAILED", "Failed"),
    )

    student = models.ForeignKey(
        Student,
        on_delete=models.CASCADE
    )

    image = models.ImageField(
        upload_to="face_queue/"
    )

    status = models.CharField(
        max_length=20,
        choices=STATUS,
        default="PENDING"
    )

    created_at = models.DateTimeField(
        auto_now_add=True
    )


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
    department = models.CharField(max_length=100)
    email = models.EmailField(unique=True)
    gender = models.CharField(max_length=10, null=True, blank=True)
    is_admin = models.BooleanField(default=False)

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
        ('Completed', 'Completed'),
    )
    timetable_slot = models.ForeignKey(Timetable, on_delete=models.CASCADE)
    date = models.DateField()
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='Pending')
    total_students = models.IntegerField(default=0)
    present_count = models.IntegerField(default=0)
    absent_count = models.IntegerField(default=0)
    unknown_count = models.IntegerField(default=0)
    processing_time_seconds = models.FloatField(default=0.0)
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

    is_admin = models.BooleanField(default=False)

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
        ('Completed', 'Completed'),
    )
    timetable_slot = models.ForeignKey(Timetable, on_delete=models.CASCADE)
    date = models.DateField()
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='Pending')
    total_students = models.IntegerField(default=0)
    present_count = models.IntegerField(default=0)
    absent_count = models.IntegerField(default=0)
    unknown_count = models.IntegerField(default=0)
    processing_time_seconds = models.FloatField(default=0.0)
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
        # 10 minutes expiry
        return (timezone.now() - self.created_at).total_seconds() < 600


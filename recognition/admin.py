from django.contrib import admin
from .models import (
    Student, FaceEmbedding, FaceEmbeddingQueue, Attendance,
    Course, Faculty, PeriodTime, Timetable, AttendanceSession,
    ExpectedStudent, EmailVerificationOTP, StudentRegistration, RegistrationImage
)

@admin.register(Student)
class StudentAdmin(admin.ModelAdmin):
    list_display = ('roll_number', 'full_name', 'department', 'year', 'section')
    search_fields = ('roll_number', 'full_name', 'email')
    list_filter = ('department', 'year', 'section')

@admin.register(FaceEmbedding)
class FaceEmbeddingAdmin(admin.ModelAdmin):
    list_display = ('student', 'created_at')
    search_fields = ('student__full_name', 'student__roll_number')

@admin.register(FaceEmbeddingQueue)
class FaceEmbeddingQueueAdmin(admin.ModelAdmin):
    list_display = ('student', 'status', 'created_at')
    list_filter = ('status',)

@admin.register(Course)
class CourseAdmin(admin.ModelAdmin):
    list_display = ('course_code', 'course_name', 'department', 'year')
    search_fields = ('course_code', 'course_name')
    list_filter = ('department', 'year')

@admin.register(Faculty)
class FacultyAdmin(admin.ModelAdmin):
    list_display = ('employee_id', 'full_name', 'department', 'email')
    search_fields = ('employee_id', 'full_name', 'email')
    list_filter = ('department',)

@admin.register(PeriodTime)
class PeriodTimeAdmin(admin.ModelAdmin):
    list_display = ('period_number', 'start_time', 'end_time')
    ordering = ('period_number',)

@admin.register(Timetable)
class TimetableAdmin(admin.ModelAdmin):
    list_display = ('faculty', 'course', 'day_of_week', 'period', 'target_department', 'target_year', 'target_section', 'semester')
    list_filter = ('day_of_week', 'semester', 'faculty', 'target_department', 'target_year', 'target_section')
    search_fields = ('faculty__full_name', 'course__course_code', 'course__course_name')

@admin.register(AttendanceSession)
class AttendanceSessionAdmin(admin.ModelAdmin):
    list_display = ('timetable_slot', 'date', 'status', 'total_students', 'present_count', 'absent_count')
    list_filter = ('status', 'date')
    search_fields = ('timetable_slot__course__course_code', 'timetable_slot__faculty__full_name')

@admin.register(Attendance)
class AttendanceAdmin(admin.ModelAdmin):
    list_display = ('student', 'session', 'present', 'similarity', 'created_at')
    list_filter = ('present', 'session__date')
    search_fields = ('student__full_name', 'student__roll_number')

@admin.register(ExpectedStudent)
class ExpectedStudentAdmin(admin.ModelAdmin):
    list_display = ('roll_number', 'full_name', 'department', 'year', 'section', 'is_registered')
    list_filter = ('department', 'year', 'section', 'is_registered')
    search_fields = ('roll_number', 'full_name', 'email')

@admin.register(EmailVerificationOTP)
class EmailVerificationOTPAdmin(admin.ModelAdmin):
    list_display = ('email', 'otp_code', 'attempts', 'is_used', 'created_at')
    list_filter = ('is_used',)
    search_fields = ('email',)

@admin.register(StudentRegistration)
class StudentRegistrationAdmin(admin.ModelAdmin):
    list_display = ('roll_number', 'full_name', 'department', 'year', 'section', 'status', 'submitted_at')
    list_filter = ('status', 'department', 'year', 'section')
    search_fields = ('roll_number', 'full_name', 'email')

@admin.register(RegistrationImage)
class RegistrationImageAdmin(admin.ModelAdmin):
    list_display = ('registration', 'pose_label', 'blur_score', 'face_width', 'validated')
    list_filter = ('pose_label', 'validated')
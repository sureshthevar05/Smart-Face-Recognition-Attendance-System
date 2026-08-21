from django.urls import path
from .views import (
    index, 
    new_index,
    api_enrollments, 
    api_attendance, 
    api_attendance_update,
    api_login,
    api_timetable,
    api_attendance_history,
    api_reports
)

urlpatterns = [
    path("", index, name="index"),
    path("test/", new_index, name="test-index"),
    path("api/auth/login/", api_login, name="api-login"),
    path("api/timetable/", api_timetable, name="api-timetable"),
    path("api/attendance/history/", api_attendance_history, name="api-attendance-history"),
    path("api/reports/", api_reports, name="api-reports"),
    path("api/enrollments/", api_enrollments, name="api-enrollments"),
    path("api/attendance/", api_attendance, name="api-attendance"),
    path("api/attendance/update/", api_attendance_update, name="attendance-update"),
]
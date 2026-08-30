from django.urls import path
from rest_framework_simplejwt.views import TokenRefreshView
from . import views
from .views import (
    index, 
    new_index,
    api_enrollments, 
    api_attendance, 
    api_attendance_update,
    api_login,
    api_timetable,
    api_timetable_assign,
    api_attendance_history,
    api_reports,
    api_metadata,
    api_admin_analytics
)

urlpatterns = [
    path("", index, name="index"),
    path("test/", new_index, name="test-index"),
    path("api/auth/login/", api_login, name="api-login"),
    path("api/auth/token/refresh/", TokenRefreshView.as_view(), name="token_refresh"),
    path("api/auth/request-otp/", views.api_request_otp, name="api-request-otp"),
    path("api/auth/verify-otp/", views.api_verify_otp, name="api-verify-otp"),
    path("api/auth/change-password/", views.api_change_password, name="api-change-password"),
    path("api/timetable/", api_timetable, name="api-timetable"),
    path("api/timetable/assign/", api_timetable_assign, name="api-timetable-assign"),
    path("api/metadata/", api_metadata, name="api-metadata"),
    path("api/admin/analytics/", api_admin_analytics, name="api-admin-analytics"),
    path("api/attendance/history/", api_attendance_history, name="api-attendance-history"),
    path("api/reports/", api_reports, name="api-reports"),
    path("api/enrollments/", api_enrollments, name="api-enrollments"),
    path("api/attendance/", api_attendance, name="api-attendance"),
    path("api/attendance/update/", api_attendance_update, name="attendance-update"),
]




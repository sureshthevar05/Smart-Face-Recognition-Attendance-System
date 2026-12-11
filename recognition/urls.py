from django.urls import path
from rest_framework_simplejwt.views import TokenRefreshView
from . import views
from . import registration_views
from .views import (
    index, 
    new_index,
    api_enrollments, 
    api_attendance, 
    api_attendance_status,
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
    path("api/attendance/status/<int:session_id>/", api_attendance_status, name="api-attendance-status"),
    path("api/attendance/update/", api_attendance_update, name="attendance-update"),

    # Student Self-Registration & Team Review APIs
    path("api/register/request-otp/", registration_views.api_register_request_otp, name="api-register-request-otp"),
    path("api/register/verify-otp/", registration_views.api_register_verify_otp, name="api-register-verify-otp"),
    path("api/register/roster/", registration_views.api_register_roster, name="api-register-roster"),
    path("api/register/validate-photo/", registration_views.api_register_validate_photo, name="api-register-validate-photo"),
    path("api/register/validate-consistency/", registration_views.api_register_validate_consistency, name="api-register-validate-consistency"),
    path("api/register/submit/", registration_views.api_register_submit, name="api-register-submit"),
    path("api/register/status/", registration_views.api_register_status, name="api-register-status"),
    path("api/register/resubmit/<str:token>/", registration_views.api_register_resubmit, name="api-register-resubmit"),
    path("api/register/photo/<int:image_id>/", registration_views.api_register_photo_serve, name="api-register-photo-serve"),

    path("api/admin/registrations/", registration_views.api_admin_registrations, name="api-admin-registrations"),
    path("api/admin/registrations/<int:reg_id>/approve/", registration_views.api_admin_registration_approve, name="api-admin-registration-approve"),
    path("api/admin/registrations/<int:reg_id>/reject/", registration_views.api_admin_registration_reject, name="api-admin-registration-reject"),
    path("api/admin/roster/import/", registration_views.api_admin_roster_import, name="api-admin-roster-import"),
]




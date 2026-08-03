from django.urls import path
from .views import upload_face, api_enrollments, api_attendance

urlpatterns = [
    path(
        "upload/",
        upload_face,
        name="upload"
    ),
    path(
        "api/enrollments/",
        api_enrollments,
        name="api-enrollments"
    ),
    path(
        "api/attendance/",
        api_attendance,
        name="api-attendance"
    ),
]
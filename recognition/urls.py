from django.urls import path
from .views import  api_enrollments, api_attendance

urlpatterns = [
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
from django.urls import path
from .views import  api_enrollments, api_attendance,api_attendance_update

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
    path('api/attendance/update/', 
        api_attendance_update, 
        name='attendance-update')
]
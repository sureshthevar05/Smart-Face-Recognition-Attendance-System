from django.urls import path
<<<<<<< Updated upstream
from .views import  api_enrollments, api_attendance,api_attendance_update
=======
from .views import api_enrollments, api_attendance, api_attendance_update
>>>>>>> Stashed changes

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
<<<<<<< Updated upstream
    path('api/attendance/update/', 
        api_attendance_update, 
        name='attendance-update')
=======
    path(
        "api/attendance/update/",
        api_attendance_update,
        name="attendance-update"
    ),
>>>>>>> Stashed changes
]
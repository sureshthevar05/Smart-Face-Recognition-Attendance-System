from django.contrib import admin
from .models import Student, FaceEmbedding, FaceEmbeddingQueue, Attendance


admin.site.register(Student)
admin.site.register(FaceEmbedding)
admin.site.register(FaceEmbeddingQueue)
admin.site.register(Attendance)
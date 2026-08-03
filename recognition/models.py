from django.db import models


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


class Attendance(models.Model):
    attendance_id = models.AutoField(primary_key=True)
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    date = models.DateTimeField()
    present = models.BooleanField(default=False)
    similarity = models.FloatField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.student.roll_number} - {self.date} - {'P' if self.present else 'A'}"
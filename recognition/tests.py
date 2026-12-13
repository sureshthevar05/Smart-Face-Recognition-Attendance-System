from io import BytesIO
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse
import numpy as np

from .ai_wrapper import ImageProcessor, Detector, Embedder, Matcher, load_image_from_upload
from .models import Student, FaceEmbedding


class AiEngineAdapterTests(TestCase):
    def test_ai_wrapper_reexports_sdk_interface(self):
        self.assertTrue(hasattr(ImageProcessor, "load"))
        self.assertTrue(hasattr(Detector, "detect"))
        self.assertTrue(hasattr(Embedder, "embed"))
        self.assertTrue(hasattr(Matcher, "match"))

    def test_load_image_from_upload_converts_uploaded_file(self):
        buffer = BytesIO()
        from PIL import Image as PILImage
        image = PILImage.new("RGB", (16, 16), color=(255, 0, 0))
        image.save(buffer, format="JPEG")
        uploaded = SimpleUploadedFile("test.jpg", buffer.getvalue(), content_type="image/jpeg")

        converted = load_image_from_upload(uploaded)

        self.assertIsInstance(converted, type(__import__("numpy").array([])))
        self.assertEqual(converted.shape[2], 3)


class AttendanceViewTests(TestCase):
    def setUp(self):
        self.student_a = Student.objects.create(
            roll_number="R001",
            full_name="Student A",
            department="CS",
            year="2",
            section="A",
            email="a@example.com",
            user_id="user-a",
        )
        self.student_b = Student.objects.create(
            roll_number="R002",
            full_name="Student B",
            department="CS",
            year="2",
            section="A",
            email="b@example.com",
            user_id="user-b",
        )

        FaceEmbedding.objects.create(
            student=self.student_a,
            embedding_vector="[1.0, 0.0, 0.0]",
        )
        FaceEmbedding.objects.create(
            student=self.student_b,
            embedding_vector="[0.0, 1.0, 0.0]",
        )

    def test_attendance_returns_all_present_students(self):
        class FakeDetector:
            def __init__(self, config=None):
                self.config = config

            def detect(self, image):
                return ["det-1", "det-2"], ["face-1", "face-2"]

        class FakeEmbedder:
            def embed(self, detections, backend_faces):
                return [
                    type("Emb", (), {"embedding": type("Vec", (), {"values": np.array([0.99, 0.01, 0.0])})()})(),
                    type("Emb", (), {"embedding": type("Vec", (), {"values": np.array([0.01, 0.99, 0.0])})()})(),
                ]

        with patch("recognition.ai_wrapper.load_image_from_upload", return_value=np.zeros((10, 10, 3), dtype=np.uint8)), \
             patch("recognition.ai_wrapper.ImageProcessor.load", return_value=np.zeros((10, 10, 3), dtype=np.uint8)), \
             patch("recognition.ai_wrapper.Detector", FakeDetector), \
             patch("recognition.ai_wrapper.Embedder", FakeEmbedder):
            uploaded = SimpleUploadedFile("photo.jpg", b"fake-image-bytes", content_type="image/jpeg")
            response = self.client.post(reverse("api-attendance"), data={"image": uploaded}, format="multipart")

        self.assertEqual(response.status_code, 200)
        self.assertIn("present", response.data)
        self.assertEqual(len(response.data["present"]), 2)
        self.assertEqual({student["display_name"] for student in response.data["present"]}, {"Student A", "Student B"})


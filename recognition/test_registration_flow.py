import json
import os
import tempfile
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.test import TestCase, override_settings
from PIL import Image as PILImage
from rest_framework.test import APIClient

from recognition.models import (
    EmailVerificationOTP,
    ExpectedStudent,
    FaceEmbedding,
    FaceEmbeddingQueue,
    Faculty,
    Student,
    StudentRegistration,
)


def _make_jpeg_file(name="test.jpg", width=640, height=480, noise=True):
    if noise:
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
        pil_img = PILImage.fromarray(arr, mode="RGB")
    else:
        pil_img = PILImage.new("RGB", (width, height), color=(180, 180, 180))
    buf = BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    return SimpleUploadedFile(name, buf.getvalue(), content_type="image/jpeg")


def _fake_detection(x1=100, y1=80, x2=300, y2=320):
    return SimpleNamespace(bounding_box=SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2))


def _fake_embedding(vec):
    return SimpleNamespace(embedding=SimpleNamespace(values=np.asarray(vec, dtype=np.float32)))


class StudentRegistrationFlowTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.media_dir = os.path.join(self.temp_dir.name, "media")
        os.makedirs(self.media_dir, exist_ok=True)
        self.admin_faculty = Faculty.objects.create(
            employee_id="AD99",
            full_name="Admin Reviewer",
            department="CSE",
            email="ad99@hindustanuniv.ac.in",
            is_admin=True,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_full_registration_reject_resubmit_approve_and_worker_flow(self):
        same_vec = np.ones(512, dtype=np.float32)
        same_vec /= np.linalg.norm(same_vec)

        other_vec = np.ones(512, dtype=np.float32)
        other_vec[:256] = -1.0
        other_vec /= np.linalg.norm(other_vec)

        with override_settings(BASE_DIR=self.temp_dir.name, MEDIA_ROOT=self.media_dir):
            # 1. Domain validation
            bad_res = self.client.post(
                "/api/register/request-otp/",
                {"email": "24cu0310001@student.hits.edu"},
                format="json",
            )
            self.assertEqual(bad_res.status_code, 400)
            self.assertEqual(bad_res.data["code"], "INVALID_DOMAIN")

            # 2. Request OTP (open mode, no ExpectedStudent CSV yet)
            email = "24cu0310001@student.hindustanuniv.ac.in"
            otp_res = self.client.post("/api/register/request-otp/", {"email": email}, format="json")
            self.assertEqual(otp_res.status_code, 200)
            otp_code = EmailVerificationOTP.objects.get(email=email, is_used=False).otp_code

            # Wrong OTP then valid OTP
            wrong_res = self.client.post(
                "/api/register/verify-otp/",
                {"email": email, "otp": "000000"},
                format="json",
            )
            self.assertEqual(wrong_res.status_code, 400)
            self.assertEqual(wrong_res.data["code"], "INVALID_OTP")

            verify_res = self.client.post(
                "/api/register/verify-otp/",
                {"email": email, "otp": otp_code},
                format="json",
            )
            self.assertEqual(verify_res.status_code, 200)
            reg_token = verify_res.data["registrationToken"]

            # 3. Roster lookup (no CSV -> allowCustomName=True, short year/section codes)
            roster_res = self.client.get(
                "/api/register/roster/",
                HTTP_X_REGISTRATION_TOKEN=reg_token,
            )
            self.assertEqual(roster_res.status_code, 200)
            self.assertEqual(roster_res.data["student"]["rollNumber"], "24CU0310001")
            self.assertTrue(roster_res.data["approvedOptions"]["allowCustomName"])
            self.assertEqual(roster_res.data["approvedOptions"]["years"], ["1", "2", "3", "4"])

            # 4. Photo validation & consistency check
            with patch("recognition.registration_utils.GLOBAL_DETECTOR") as mock_det, \
                 patch("recognition.registration_utils.GLOBAL_EMBEDDER") as mock_emb:
                mock_det.detect.return_value = ([_fake_detection()], ["face"])
                mock_emb.embed.return_value = [_fake_embedding(same_vec)]

                val_res = self.client.post(
                    "/api/register/validate-photo/",
                    {"pose": "front", "image": _make_jpeg_file("front.jpg")},
                    format="multipart",
                    HTTP_X_REGISTRATION_TOKEN=reg_token,
                )
                self.assertEqual(val_res.status_code, 200)
                self.assertTrue(val_res.data["valid"])

                # Consistency pass
                cons_res = self.client.post(
                    "/api/register/validate-consistency/",
                    {
                        "front": _make_jpeg_file("f.jpg"),
                        "left": _make_jpeg_file("l.jpg"),
                        "right": _make_jpeg_file("r.jpg"),
                    },
                    format="multipart",
                    HTTP_X_REGISTRATION_TOKEN=reg_token,
                )
                self.assertEqual(cons_res.status_code, 200)
                self.assertTrue(cons_res.data["consistent"])

                # 5. Submit Registration
                details = {
                    "rollNumber": "24CU0310001",
                    "fullName": "Test CSE Student",
                    "department": "CSE",
                    "year": "3",
                    "section": "C",
                    "email": email,
                }
                sub_res = self.client.post(
                    "/api/register/submit/",
                    {
                        "details": json.dumps(details),
                        "front": _make_jpeg_file("f.jpg"),
                        "left": _make_jpeg_file("l.jpg"),
                        "right": _make_jpeg_file("r.jpg"),
                    },
                    format="multipart",
                    HTTP_X_REGISTRATION_TOKEN=reg_token,
                )
                self.assertEqual(sub_res.status_code, 201)
                self.assertEqual(sub_res.data["status"], "PENDING_REVIEW")

            reg = StudentRegistration.objects.get(roll_number="24CU0310001")
            self.assertEqual(reg.images.count(), 3)

            # 6. Admin rejects -> generates resubmit token -> student validates & resubmits
            self.client.force_authenticate(user=self.admin_faculty.user)
            list_res = self.client.get("/api/admin/registrations/?status=PENDING_REVIEW")
            self.assertEqual(list_res.status_code, 200)
            self.assertEqual(len(list_res.data["results"]), 1)

            rej_res = self.client.post(
                f"/api/admin/registrations/{reg.id}/reject/",
                {"reason": "Wearing glasses"},
                format="json",
            )
            self.assertEqual(rej_res.status_code, 200)
            reg.refresh_from_db()
            resubmit_token = str(reg.resubmit_token)

            self.client.force_authenticate(user=None)
            get_rej = self.client.get(f"/api/register/resubmit/{resubmit_token}/")
            self.assertEqual(get_rej.status_code, 200)
            self.assertEqual(get_rej.data["rejectionReason"], "Wearing glasses")

            with patch("recognition.registration_utils.GLOBAL_DETECTOR") as mock_det, \
                 patch("recognition.registration_utils.GLOBAL_EMBEDDER") as mock_emb:
                mock_det.detect.return_value = ([_fake_detection()], ["face"])
                mock_emb.embed.return_value = [_fake_embedding(same_vec)]

                # Validate photo using resubmit_token in X-Registration-Token
                resub_val = self.client.post(
                    "/api/register/validate-photo/",
                    {"pose": "left", "image": _make_jpeg_file("left.jpg")},
                    format="multipart",
                    HTTP_X_REGISTRATION_TOKEN=resubmit_token,
                )
                self.assertEqual(resub_val.status_code, 200)
                self.assertTrue(resub_val.data["valid"])

                resub_post = self.client.post(
                    f"/api/register/resubmit/{resubmit_token}/",
                    {
                        "front": _make_jpeg_file("f2.jpg"),
                        "left": _make_jpeg_file("l2.jpg"),
                        "right": _make_jpeg_file("r2.jpg"),
                    },
                    format="multipart",
                )
                self.assertEqual(resub_post.status_code, 200)
                self.assertEqual(resub_post.data["status"], "PENDING_REVIEW")

            # Single-use resubmit token check
            reuse_res = self.client.get(f"/api/register/resubmit/{resubmit_token}/")
            self.assertEqual(reuse_res.status_code, 401)

            # 7. Admin approves -> moves to gallery & queues job
            self.client.force_authenticate(user=self.admin_faculty.user)
            with patch("recognition.registration_views.enqueue_embedding_job") as mock_enq:
                with self.captureOnCommitCallbacks(execute=True):
                    app_res = self.client.post(f"/api/admin/registrations/{reg.id}/approve/")
                self.assertEqual(app_res.status_code, 200)
                mock_enq.assert_called_once()

            reg.refresh_from_db()
            self.assertEqual(reg.status, "APPROVED")
            self.assertEqual(FaceEmbeddingQueue.objects.filter(registration=reg, status="PENDING").count(), 1)
            for img in reg.images.all():
                self.assertTrue(img.file_path.startswith("gallery/"))
                self.assertTrue(os.path.isfile(os.path.join(self.temp_dir.name, img.file_path)))

            # 8. Background worker processes queue -> generates FaceEmbedding
            with patch("recognition.async_tasks.GLOBAL_DETECTOR") as w_det, \
                 patch("recognition.async_tasks.GLOBAL_EMBEDDER") as w_emb:
                w_det.detect.return_value = ([_fake_detection()], ["face"])
                w_emb.embed.return_value = [_fake_embedding(same_vec)]
                call_command("run_embedding_worker", once=True)

            reg.refresh_from_db()
            self.assertEqual(reg.status, "EMBEDDED")
            student = Student.objects.get(roll_number="24CU0310001")
            self.assertTrue(FaceEmbedding.objects.filter(student=student).exists())

            # 9. Re-registering same email now returns 409 ALREADY_REGISTERED
            self.client.force_authenticate(user=None)
            dup_res = self.client.post("/api/register/request-otp/", {"email": email}, format="json")
            self.assertEqual(dup_res.status_code, 409)
            self.assertEqual(dup_res.data["code"], "ALREADY_REGISTERED")

    def test_consistency_mismatch_rejected(self):
        vec_a = np.ones(512, dtype=np.float32)
        vec_b = -np.ones(512, dtype=np.float32)

        with override_settings(BASE_DIR=self.temp_dir.name, MEDIA_ROOT=self.media_dir):
            email = "24cu0310002@student.hindustanuniv.ac.in"
            self.client.post("/api/register/request-otp/", {"email": email}, format="json")
            otp_code = EmailVerificationOTP.objects.get(email=email, is_used=False).otp_code
            reg_token = self.client.post(
                "/api/register/verify-otp/",
                {"email": email, "otp": otp_code},
                format="json",
            ).data["registrationToken"]

            with patch("recognition.registration_utils.GLOBAL_DETECTOR") as mock_det, \
                 patch("recognition.registration_utils.GLOBAL_EMBEDDER") as mock_emb:
                mock_det.detect.return_value = ([_fake_detection()], ["face"])
                mock_emb.embed.side_effect = [
                    [_fake_embedding(vec_a)],
                    [_fake_embedding(vec_b)],
                    [_fake_embedding(vec_a)],
                ]

                res = self.client.post(
                    "/api/register/validate-consistency/",
                    {
                        "front": _make_jpeg_file("f.jpg"),
                        "left": _make_jpeg_file("l.jpg"),
                        "right": _make_jpeg_file("r.jpg"),
                    },
                    format="multipart",
                    HTTP_X_REGISTRATION_TOKEN=reg_token,
                )
                self.assertEqual(res.status_code, 200)
                self.assertFalse(res.data["consistent"])
                self.assertEqual(res.data["mismatchedPoses"], ["left"])

    def test_upfront_duplicate_face_blocked_privacy_safe(self):
        enrolled_vec = np.zeros(512, dtype=np.float32)
        enrolled_vec[0] = 1.0

        enrolled_student = Student.objects.create(
            roll_number="22CU0310777",
            full_name="Existing Enrolled Senior",
            department="CSE",
            year="4",
            section="A",
            email="22cu0310777@student.hindustanuniv.ac.in",
            user_id="22CU0310777",
        )
        FaceEmbedding.objects.create(
            student=enrolled_student,
            embedding_vector=json.dumps(enrolled_vec.tolist()),
        )

        with override_settings(BASE_DIR=self.temp_dir.name, MEDIA_ROOT=self.media_dir):
            email = "24cu0310003@student.hindustanuniv.ac.in"
            self.client.post("/api/register/request-otp/", {"email": email}, format="json")
            otp_code = EmailVerificationOTP.objects.get(email=email, is_used=False).otp_code
            reg_token = self.client.post(
                "/api/register/verify-otp/",
                {"email": email, "otp": otp_code},
                format="json",
            ).data["registrationToken"]

            with patch("recognition.registration_utils.GLOBAL_DETECTOR") as mock_det, \
                 patch("recognition.registration_utils.GLOBAL_EMBEDDER") as mock_emb:
                mock_det.detect.return_value = ([_fake_detection()], ["face"])
                mock_emb.embed.return_value = [_fake_embedding(enrolled_vec)]

                # 1. Blocked upfront on /validate-photo/
                val_res = self.client.post(
                    "/api/register/validate-photo/",
                    {"pose": "front", "image": _make_jpeg_file("front.jpg")},
                    format="multipart",
                    HTTP_X_REGISTRATION_TOKEN=reg_token,
                )
                self.assertEqual(val_res.status_code, 200)
                self.assertFalse(val_res.data["valid"])
                self.assertIn("DUPLICATE_FACE", val_res.data["issues"])
                # Privacy check: never expose existing student's name/roll/email
                msg = val_res.data["message"]
                self.assertNotIn("22CU0310777", msg)
                self.assertNotIn("Existing Enrolled Senior", msg)

                # 2. Also blocked if someone bypasses validate-photo and calls /submit/ directly
                sub_res = self.client.post(
                    "/api/register/submit/",
                    {
                        "details": json.dumps({
                            "rollNumber": "24CU0310003",
                            "fullName": "Impersonator",
                            "department": "CSE",
                            "year": "2",
                            "section": "B",
                            "email": email,
                        }),
                        "front": _make_jpeg_file("f.jpg"),
                        "left": _make_jpeg_file("l.jpg"),
                        "right": _make_jpeg_file("r.jpg"),
                    },
                    format="multipart",
                    HTTP_X_REGISTRATION_TOKEN=reg_token,
                )
                self.assertEqual(sub_res.status_code, 400)
                self.assertNotIn("22CU0310777", sub_res.data["error"])

    def test_oversized_upload_rejected_before_decode(self):
        with override_settings(
            BASE_DIR=self.temp_dir.name,
            MEDIA_ROOT=self.media_dir,
            MAX_REGISTRATION_IMAGE_BYTES=1024,
        ):
            email = "24cu0310004@student.hindustanuniv.ac.in"
            self.client.post("/api/register/request-otp/", {"email": email}, format="json")
            otp_code = EmailVerificationOTP.objects.get(email=email, is_used=False).otp_code
            reg_token = self.client.post(
                "/api/register/verify-otp/",
                {"email": email, "otp": otp_code},
                format="json",
            ).data["registrationToken"]

            big_file = SimpleUploadedFile("big.jpg", b"x" * 2048, content_type="image/jpeg")
            val_res = self.client.post(
                "/api/register/validate-photo/",
                {"pose": "front", "image": big_file},
                format="multipart",
                HTTP_X_REGISTRATION_TOKEN=reg_token,
            )
            self.assertEqual(val_res.status_code, 200)
            self.assertFalse(val_res.data["valid"])
            self.assertIn("INVALID_IMAGE", val_res.data["issues"])
            self.assertIn("too large", val_res.data["message"].lower())

from unittest.mock import patch

from django.core import mail
from django.test import TestCase, override_settings
from django.urls import reverse

from .models import Faculty, PasswordResetOTP


class FacultyPasswordResetOTPTests(TestCase):
    def setUp(self):
        self.faculty = Faculty.objects.create(
            employee_id="CSF143",
            full_name="Dr. Ada Lovelace",
            department="CSE",
            email="ada.lovelace@hindustanuniv.ac.in",
        )

    @override_settings(
        EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
        DEFAULT_FROM_EMAIL="HSFAS Portal <noreply@hindustanuniv.ac.in>",
    )
    def test_request_otp_sends_email_and_verifies_password_reset(self):
        response = self.client.post(
            reverse("api-request-otp"),
            {"employee_id": "CSF143"},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["email"], "ad***@hindustanuniv.ac.in")
        self.assertEqual(len(mail.outbox), 1)
        sent = mail.outbox[0]
        self.assertEqual(sent.to, ["ada.lovelace@hindustanuniv.ac.in"])
        self.assertIn("HSFAS Faculty Password Reset OTP", sent.subject)

        otp_record = PasswordResetOTP.objects.get(user=self.faculty.user)
        self.assertIn(otp_record.otp_code, sent.body)
        self.assertEqual(len(sent.alternatives), 1)
        html_body, mimetype = sent.alternatives[0]
        self.assertEqual(mimetype, "text/html")
        self.assertIn("cid:hindustan_logo", html_body)
        self.assertIn("cid:hsfas_logo", html_body)
        self.assertEqual(len(sent.related_images), 3)
        raw_mime = sent.message().as_string()
        self.assertIn("multipart/related", raw_mime)
        self.assertIn("Content-Disposition: inline", raw_mime)
        self.assertNotIn("Content-Disposition: attachment", raw_mime)
        self.assertIn("Content-ID: <hindustan_logo>", raw_mime)

        verify_res = self.client.post(
            reverse("api-verify-otp"),
            {
                "employee_id": "CSF143",
                "otp": otp_record.otp_code,
                "new_password": "NewStrongPassword!1",
            },
            content_type="application/json",
        )
        self.assertEqual(verify_res.status_code, 200)
        self.faculty.user.refresh_from_db()
        self.assertTrue(self.faculty.user.check_password("NewStrongPassword!1"))
        self.assertFalse(PasswordResetOTP.objects.filter(user=self.faculty.user).exists())

    def test_request_otp_returns_500_and_cleans_up_otp_when_send_fails(self):
        with patch("recognition.views.send_hsfas_email", side_effect=RuntimeError("SMTP down")):
            response = self.client.post(
                reverse("api-request-otp"),
                {"employee_id": "CSF143"},
                content_type="application/json",
            )

        self.assertEqual(response.status_code, 500)
        self.assertFalse(PasswordResetOTP.objects.filter(user=self.faculty.user).exists())

    def test_request_otp_requires_email_on_faculty_account(self):
        self.faculty.email = ""
        self.faculty.save()
        self.faculty.user.email = ""
        self.faculty.user.save()

        response = self.client.post(
            reverse("api-request-otp"),
            {"employee_id": "CSF143"},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertFalse(PasswordResetOTP.objects.filter(user=self.faculty.user).exists())

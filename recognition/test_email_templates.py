from django.core import mail
from django.test import TestCase, override_settings

from .email_templates import (
    build_approval_email,
    build_faculty_reset_otp_email,
    build_rejection_email,
    build_student_otp_email,
    send_hsfas_email,
)


class EmailTemplatesTests(TestCase):
    @override_settings(
        EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
        DEFAULT_FROM_EMAIL="HSFAS Portal <noreply@hindustanuniv.ac.in>",
        STUDENT_PORTAL_URL="https://hsfas.vercel.app",
    )
    def test_all_four_templates_render_html_escape_and_attach_inline_logos(self):
        cases = [
            build_student_otp_email("24cu0310001@student.hindustanuniv.ac.in", "482910"),
            build_faculty_reset_otp_email("Dr. Ada <script>", "CSF143", "654321"),
            build_approval_email(
                full_name="V. Keerthana",
                roll_number="23CU0310346",
                department="CSE",
                year="3",
                section="A",
            ),
            build_rejection_email(
                full_name="V. Keerthana",
                roll_number="23CU0310346",
                reason="Wearing <glasses> & cap",
                resubmit_link="https://hsfas.vercel.app/register/resubmit/abc-123",
            ),
        ]

        for subject, text_body, html_body in cases:
            send_hsfas_email(
                subject=subject,
                text_body=text_body,
                html_body=html_body,
                recipient_list=["student@student.hindustanuniv.ac.in"],
                fail_silently=False,
            )

        self.assertEqual(len(mail.outbox), 4)
        for msg in mail.outbox:
            self.assertEqual(len(msg.alternatives), 1)
            html_content, mimetype = msg.alternatives[0]
            self.assertEqual(mimetype, "text/html")
            self.assertIn("cid:hindustan_logo", html_content)
            self.assertIn("cid:hindustan_40_badge", html_content)
            self.assertIn("cid:hsfas_logo", html_content)
            self.assertEqual(len(msg.related_images), 3)
            raw_mime = msg.message().as_string()
            self.assertIn("multipart/related", raw_mime)
            self.assertIn("Content-Disposition: inline", raw_mime)
            self.assertNotIn("Content-Disposition: attachment", raw_mime)
            self.assertIn("Content-ID: <hindustan_logo>", raw_mime)
            self.assertIn("Content-ID: <hindustan_40_badge>", raw_mime)
            self.assertIn("Content-ID: <hsfas_logo>", raw_mime)

        # Verify dynamic text is HTML-escaped
        faculty_html = mail.outbox[1].alternatives[0][0]
        self.assertNotIn("<script>", faculty_html)
        self.assertIn("&lt;script&gt;", faculty_html)

        reject_html = mail.outbox[3].alternatives[0][0]
        self.assertNotIn("<glasses>", reject_html)
        self.assertIn("&lt;glasses&gt;", reject_html)
        self.assertIn("https://hsfas.vercel.app/register/resubmit/abc-123", reject_html)

        approve_html = mail.outbox[2].alternatives[0][0]
        self.assertIn("https://hsfas.vercel.app/register/status", approve_html)

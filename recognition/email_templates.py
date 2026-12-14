from html import escape
import os

from django.conf import settings
from django.core.mail import EmailMultiAlternatives

EMAIL_ASSETS_DIR = os.path.join(os.path.dirname(__file__), 'email_assets')

_INLINE_LOGOS = (
    ('hindustan_logo', 'hindustan-logo.png'),
    ('hindustan_40_badge', 'hindustan-40-badge.png'),
    ('hsfas_logo', 'hsfas-logo.png'),
)


def _portal_base_url() -> str:
    return getattr(settings, 'STUDENT_PORTAL_URL', 'http://localhost:3000').rstrip('/')


def _use_inline_cid() -> bool:
    backend = str(getattr(settings, 'EMAIL_BACKEND', '')).lower()
    return 'console' not in backend


def _logo_src(cid: str, filename: str) -> str:
    if _use_inline_cid():
        return f'cid:{cid}'
    return f'{_portal_base_url()}/assets/{filename}'


def _render_email_shell(
    *,
    badge_text: str,
    badge_bg: str,
    badge_color: str,
    badge_border: str,
    heading: str,
    body_html: str,
) -> str:
    hits_logo_src = _logo_src('hindustan_logo', 'hindustan-logo.png')
    badge40_src = _logo_src('hindustan_40_badge', 'hindustan-40-badge.png')
    hsfas_logo_src = _logo_src('hsfas_logo', 'hsfas-logo.png')

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{escape(heading)}</title>
</head>
<body style="margin:0;padding:0;background-color:#E9EDF5;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#334155;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="background-color:#E9EDF5;padding:24px 12px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="max-width:600px;width:100%;background-color:#FFFFFF;border:1px solid #CBD5E1;border-radius:14px;overflow:hidden;">
          <!-- Top Royal Blue Accent Stripe -->
          <tr>
            <td style="height:4px;background-color:#2563EB;font-size:0;line-height:0;">&nbsp;</td>
          </tr>

          <!-- White University Letterhead Header -->
          <tr>
            <td style="padding:18px 24px 14px 24px;border-bottom:1px solid #E2E8F0;background-color:#FFFFFF;">
              <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0">
                <tr>
                  <td align="left" valign="middle">
                    <table role="presentation" cellspacing="0" cellpadding="0" border="0">
                      <tr>
                        <td valign="middle" style="padding-right:8px;">
                          <img src="{escape(hits_logo_src)}" alt="Hindustan Institute of Technology &amp; Science" height="36" style="display:block;height:36px;width:auto;border:0;" />
                        </td>
                        <td valign="middle">
                          <img src="{escape(badge40_src)}" alt="40 Years of Excellence" height="36" style="display:block;height:36px;width:auto;border:0;" />
                        </td>
                      </tr>
                    </table>
                  </td>
                  <td align="right" valign="middle">
                    <table role="presentation" cellspacing="0" cellpadding="0" border="0" style="background-color:#0B1E4D;border-radius:10px;">
                      <tr>
                        <td valign="middle" style="padding:6px 10px 6px 10px;">
                          <table role="presentation" cellspacing="0" cellpadding="0" border="0">
                            <tr>
                              <td valign="middle" style="padding-right:7px;">
                                <img src="{escape(hsfas_logo_src)}" alt="HSFAS" height="24" style="display:block;height:24px;width:auto;border:0;" />
                              </td>
                              <td valign="middle" style="color:#FFFFFF;font-size:14px;font-weight:800;letter-spacing:0.5px;white-space:nowrap;">
                                HSFAS
                              </td>
                            </tr>
                          </table>
                        </td>
                      </tr>
                    </table>
                  </td>
                </tr>
              </table>
            </td>
          </tr>

          <!-- Main Body -->
          <tr>
            <td style="padding:26px 28px 24px 28px;">
              <span style="display:inline-block;padding:5px 12px;border-radius:999px;background-color:{badge_bg};color:{badge_color};border:1px solid {badge_border};font-size:11px;font-weight:700;letter-spacing:0.6px;text-transform:uppercase;">
                {escape(badge_text)}
              </span>

              <h1 style="margin:14px 0 10px 0;font-size:22px;line-height:1.3;font-weight:800;color:#0B1E4D;">
                {escape(heading)}
              </h1>

              {body_html}
            </td>
          </tr>

          <!-- Footer -->
          <tr>
            <td style="background-color:#F8FAFC;border-top:1px solid #E2E8F0;padding:14px 24px;text-align:center;">
              <p style="margin:0;font-size:12px;line-height:1.5;color:#64748B;">
                Automated message from <strong style="color:#0B1E4D;">HSFAS Portal</strong> &bull; Hindustan Institute of Technology &amp; Science
              </p>
            </td>
          </tr>
        </table>
      </td>
    </tr>
  </table>
</body>
</html>"""


def _otp_box_html(otp_code: str, expiry_minutes: int = 10) -> str:
    spaced = ' '.join(list(str(otp_code).strip()))
    return f"""
      <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="margin:20px 0;background-color:#EFF4FF;border:1px solid #BFDBFE;border-radius:12px;">
        <tr>
          <td align="center" style="padding:20px 16px;">
            <p style="margin:0 0 6px 0;font-size:11px;font-weight:700;letter-spacing:0.8px;text-transform:uppercase;color:#1D4ED8;">
              One-Time Verification Code
            </p>
            <p style="margin:0;font-family:'Courier New',Courier,monospace;font-size:32px;font-weight:800;letter-spacing:4px;color:#0B1E4D;">
              {escape(spaced)}
            </p>
            <p style="margin:8px 0 0 0;font-size:12px;color:#475569;">
              Valid for {expiry_minutes} minutes &bull; Do not share this code with anyone
            </p>
          </td>
        </tr>
      </table>"""


def build_student_otp_email(email: str, otp_code: str) -> tuple[str, str, str]:
    subject = 'HSFAS Student Registration Verification Code'
    text_body = (
        f"Hi,\n\n"
        f"Your 6-digit HSFAS student registration verification code for {email} is: {otp_code}\n\n"
        "This code expires in 10 minutes. Do not share it with anyone.\n\n"
        "— HSFAS Portal, Hindustan Institute of Technology & Science"
    )
    body_html = f"""
      <p style="margin:0 0 12px 0;font-size:15px;line-height:1.6;color:#334155;">
        Use the 6-digit verification code below to verify <strong style="color:#0B1E4D;">{escape(email)}</strong> and continue your HSFAS facial registration:
      </p>
      {_otp_box_html(otp_code, 10)}
      <p style="margin:0;font-size:13px;line-height:1.5;color:#64748B;">
        If you did not request this code, you can safely ignore this email.
      </p>"""
    html_body = _render_email_shell(
        badge_text='Email Verification',
        badge_bg='#EFF4FF',
        badge_color='#1D4ED8',
        badge_border='#BFDBFE',
        heading='Verify Your University Email',
        body_html=body_html,
    )
    return subject, text_body, html_body


def build_faculty_reset_otp_email(full_name: str, employee_id: str, otp_code: str) -> tuple[str, str, str]:
    subject = 'HSFAS Faculty Password Reset OTP'
    text_body = (
        f"Hi {full_name} ({employee_id}),\n\n"
        f"Your 6-digit password reset OTP is: {otp_code}\n\n"
        "This code expires in 10 minutes. If you did not request a password reset, please ignore this email.\n\n"
        "— HSFAS Portal, Hindustan Institute of Technology & Science"
    )
    body_html = f"""
      <p style="margin:0 0 6px 0;font-size:15px;line-height:1.6;color:#334155;">
        Hi <strong style="color:#0B1E4D;">{escape(full_name)}</strong> ({escape(employee_id)}),
      </p>
      <p style="margin:0 0 12px 0;font-size:15px;line-height:1.6;color:#334155;">
        Enter the 6-digit code below in the HSFAS mobile or web portal to reset your faculty password:
      </p>
      {_otp_box_html(otp_code, 10)}
      <p style="margin:0;font-size:13px;line-height:1.5;color:#64748B;">
        If you did not request a password reset, no changes have been made to your account.
      </p>"""
    html_body = _render_email_shell(
        badge_text='Password Reset',
        badge_bg='#EFF4FF',
        badge_color='#1D4ED8',
        badge_border='#BFDBFE',
        heading='Faculty Password Reset Code',
        body_html=body_html,
    )
    return subject, text_body, html_body


def build_approval_email(
    *,
    full_name: str,
    roll_number: str,
    department: str,
    year: str,
    section: str,
) -> tuple[str, str, str]:
    status_url = f"{_portal_base_url()}/register/status"
    subject = 'HSFAS Registration Approved'
    text_body = (
        f"Hi {full_name} ({roll_number}),\n\n"
        "Your student face registration photos have been approved by the review team "
        "and queued for embedding generation.\n\n"
        f"Department: {department} | Year: {year} | Section: {section}\n"
        f"Check status: {status_url}\n\n"
        "— HSFAS Portal, Hindustan Institute of Technology & Science"
    )
    body_html = f"""
      <p style="margin:0 0 6px 0;font-size:15px;line-height:1.6;color:#334155;">
        Hi <strong style="color:#0B1E4D;">{escape(full_name)}</strong> ({escape(roll_number)}),
      </p>
      <p style="margin:0 0 16px 0;font-size:15px;line-height:1.6;color:#334155;">
        Great news! Your submitted facial registration photos have been approved by the review team and queued for classroom attendance embedding generation.
      </p>

      <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="margin:0 0 22px 0;background-color:#F8FAFC;border:1px solid #E2E8F0;border-radius:12px;">
        <tr>
          <td style="padding:14px 16px;">
            <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0">
              <tr>
                <td width="50%" style="padding:4px 8px 8px 0;vertical-align:top;">
                  <div style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748B;">Student Name</div>
                  <div style="font-size:14px;font-weight:700;color:#0B1E4D;margin-top:2px;">{escape(full_name)}</div>
                </td>
                <td width="50%" style="padding:4px 0 8px 8px;vertical-align:top;">
                  <div style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748B;">Roll Number</div>
                  <div style="font-size:14px;font-weight:700;color:#0B1E4D;margin-top:2px;">{escape(roll_number)}</div>
                </td>
              </tr>
              <tr>
                <td width="50%" style="padding:4px 8px 0 0;vertical-align:top;">
                  <div style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748B;">Class</div>
                  <div style="font-size:14px;font-weight:600;color:#334155;margin-top:2px;">{escape(department)} &bull; Year {escape(str(year))} &bull; Sec {escape(section)}</div>
                </td>
                <td width="50%" style="padding:4px 0 0 8px;vertical-align:top;">
                  <div style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748B;">Status</div>
                  <div style="font-size:14px;font-weight:700;color:#15803D;margin-top:2px;">Approved &amp; Queued</div>
                </td>
              </tr>
            </table>
          </td>
        </tr>
      </table>

      <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0">
        <tr>
          <td align="center" style="padding-bottom:6px;">
            <a href="{escape(status_url)}" style="display:inline-block;background-color:#0B1E4D;color:#FFFFFF;text-decoration:none;font-size:14px;font-weight:700;padding:12px 26px;border-radius:10px;">
              Check Registration Status
            </a>
          </td>
        </tr>
      </table>"""
    html_body = _render_email_shell(
        badge_text='Registration Approved',
        badge_bg='#DCFCE7',
        badge_color='#15803D',
        badge_border='#86EFAC',
        heading='Your Face Profile Is Approved',
        body_html=body_html,
    )
    return subject, text_body, html_body


def build_rejection_email(
    *,
    full_name: str,
    roll_number: str,
    reason: str,
    resubmit_link: str,
) -> tuple[str, str, str]:
    subject = 'HSFAS Registration Action Required: Please Retake Photos'
    text_body = (
        f"Hi {full_name} ({roll_number}),\n\n"
        f"Your registration photos were rejected for the following reason:\n{reason}\n\n"
        f"Please retake all three photos using this link (no OTP needed):\n{resubmit_link}\n\n"
        "— HSFAS Portal, Hindustan Institute of Technology & Science"
    )
    body_html = f"""
      <p style="margin:0 0 6px 0;font-size:15px;line-height:1.6;color:#334155;">
        Hi <strong style="color:#0B1E4D;">{escape(full_name)}</strong> ({escape(roll_number)}),
      </p>
      <p style="margin:0 0 16px 0;font-size:15px;line-height:1.6;color:#334155;">
        Your submitted facial registration photos could not be verified and need to be retaken.
      </p>

      <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="margin:0 0 22px 0;background-color:#FEF2F2;border-left:4px solid #DC2626;border-radius:8px;">
        <tr>
          <td style="padding:14px 16px;">
            <p style="margin:0 0 4px 0;font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:0.4px;color:#B91C1C;">
              Reason for Rejection
            </p>
            <p style="margin:0;font-size:14px;line-height:1.5;color:#1E293B;font-weight:600;">
              {escape(reason)}
            </p>
          </td>
        </tr>
      </table>

      <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0">
        <tr>
          <td align="center">
            <a href="{escape(resubmit_link)}" style="display:inline-block;background-color:#0B1E4D;color:#FFFFFF;text-decoration:none;font-size:14px;font-weight:700;padding:13px 28px;border-radius:10px;">
              Retake All 3 Photos
            </a>
          </td>
        </tr>
        <tr>
          <td align="center" style="padding-top:8px;padding-bottom:18px;">
            <p style="margin:0;font-size:12px;color:#64748B;">
              No OTP needed &bull; Direct secure link
            </p>
          </td>
        </tr>
      </table>

      <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="background-color:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;">
        <tr>
          <td align="center" style="padding:11px 14px;font-size:12px;color:#475569;">
            <strong style="color:#0B1E4D;">Tips:</strong> Good lighting &bull; Neutral expression &bull; No glasses, cap, or mask
          </td>
        </tr>
      </table>

      <p style="margin:14px 0 0 0;font-size:11px;line-height:1.5;color:#94A3B8;word-break:break-all;">
        If the button above doesn't work, copy and open this link:<br />
        <a href="{escape(resubmit_link)}" style="color:#2563EB;">{escape(resubmit_link)}</a>
      </p>"""
    html_body = _render_email_shell(
        badge_text='Action Required',
        badge_bg='#FEF3C7',
        badge_color='#B45309',
        badge_border='#FCD34D',
        heading='Please Retake Your Registration Photos',
        body_html=body_html,
    )
    return subject, text_body, html_body


class InlineLogoEmailMessage(EmailMultiAlternatives):
    """Django 6.0 EmailMultiAlternatives subclass that embeds CID logos as multipart/related."""

    def __init__(self, *args, related_images=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.related_images = related_images or []

    def _add_bodies(self, msg):
        super()._add_bodies(msg)
        if not self.related_images:
            return msg
        html_part = msg.get_body(preferencelist=('html',))
        if html_part is not None:
            for cid, filename, data in self.related_images:
                html_part.add_related(
                    data,
                    maintype='image',
                    subtype='png',
                    cid=f'<{cid}>',
                    filename=filename,
                )
        return msg


def send_hsfas_email(
    *,
    subject: str,
    text_body: str,
    html_body: str,
    recipient_list: list[str],
    fail_silently: bool = False,
) -> int:
    related_images = []
    if _use_inline_cid():
        for cid, filename in _INLINE_LOGOS:
            asset_path = os.path.join(EMAIL_ASSETS_DIR, filename)
            if not os.path.isfile(asset_path):
                continue
            with open(asset_path, 'rb') as fp:
                related_images.append((cid, filename, fp.read()))

    msg = InlineLogoEmailMessage(
        subject=subject,
        body=text_body,
        from_email=settings.DEFAULT_FROM_EMAIL,
        to=recipient_list,
        related_images=related_images,
    )
    msg.attach_alternative(html_body, 'text/html')
    return msg.send(fail_silently=fail_silently)

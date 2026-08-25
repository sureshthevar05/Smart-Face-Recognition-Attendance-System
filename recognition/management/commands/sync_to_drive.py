import os
from urllib.parse import urlparse
from django.core.management.base import BaseCommand
from django.conf import settings
from recognition.models import SessionImage

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseUpload

class Command(BaseCommand):
    help = 'Syncs locally saved annotated images to Google Drive using OAuth'

    def handle(self, *args, **kwargs):
        # We use the full drive scope so the script can see your manual folder
        SCOPES = ['https://www.googleapis.com/auth/drive']
        
        CLIENT_SECRET_FILE = os.path.join(settings.BASE_DIR, 'client_secret.json')
        TOKEN_FILE = os.path.join(settings.BASE_DIR, 'token.json')
        FOLDER_ID = os.environ.get("GOOGLE_DRIVE_FOLDER_ID")
        
        if not FOLDER_ID:
            self.stdout.write(self.style.ERROR("GOOGLE_DRIVE_FOLDER_ID environment variable is missing"))
            return

        creds = None
        # Check if we already have a saved token from a previous run
        if os.path.exists(TOKEN_FILE):
            creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
            
        # If there are no (valid) credentials available, let the user log in.
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not os.path.exists(CLIENT_SECRET_FILE):
                    self.stdout.write(self.style.ERROR(f"Missing {CLIENT_SECRET_FILE}"))
                    self.stdout.write("Please place the downloaded JSON file in the backend root and name it 'client_secret.json'")
                    return
                # This will pop open a browser window for the very first authentication
                flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRET_FILE, SCOPES)
                creds = flow.run_local_server(port=0)
            
            # Save the credentials for the next automated cron run
            with open(TOKEN_FILE, 'w') as token:
                token.write(creds.to_json())

        try:
            service = build('drive', 'v3', credentials=creds)
        except Exception as e:
            self.stdout.write(self.style.ERROR(f"Failed to connect to Google Drive API: {e}"))
            return

        unsynced_images = SessionImage.objects.filter(is_synced_to_drive=False)
        if not unsynced_images.exists():
            self.stdout.write(self.style.SUCCESS("No images pending sync."))
            return

        for img_obj in unsynced_images:
            local_url = img_obj.image_url
            
            # Convert URL to local path
            parsed_url = urlparse(local_url)
            path_parts = parsed_url.path.split('/media/')
            if len(path_parts) != 2:
                self.stdout.write(self.style.WARNING(f"Could not parse media path from {local_url}"))
                continue
                
            local_path = os.path.join(settings.MEDIA_ROOT, path_parts[1])
            
            if not os.path.exists(local_path):
                self.stdout.write(self.style.WARNING(f"File not found on disk: {local_path}"))
                continue

            filename = os.path.basename(local_path)
            file_metadata = {
                'name': filename,
                'parents': [FOLDER_ID]
            }

            try:
                self.stdout.write(f"Uploading {filename} to Google Drive...")
                # Explicitly open and close the file to prevent Windows File Lock (WinError 32)
                with open(local_path, 'rb') as fd:
                    media = MediaIoBaseUpload(fd, mimetype='image/jpeg', resumable=True)
                    file = service.files().create(body=file_metadata, media_body=media, fields='id').execute()
                    
                file_id = file.get('id')
                
                # Make the file public (Anyone with the link can view)
                permission = {
                    'type': 'anyone',
                    'role': 'reader'
                }
                service.permissions().create(fileId=file_id, body=permission).execute()

                # Update the database with the direct viewing URL
                direct_url = f"https://drive.google.com/uc?export=view&id={file_id}"
                img_obj.image_url = direct_url
                img_obj.is_synced_to_drive = True
                img_obj.save()

                # Safely Delete the local file
                try:
                    os.remove(local_path)
                    self.stdout.write(self.style.SUCCESS(f"Successfully synced and cleaned up {filename}"))
                except OSError as e:
                    self.stdout.write(self.style.WARNING(f"Uploaded successfully, but failed to delete local file: {e}"))
                
            except Exception as e:
                self.stdout.write(self.style.ERROR(f"Error processing {filename}: {e}"))

        self.stdout.write(self.style.SUCCESS("Drive sync complete!"))

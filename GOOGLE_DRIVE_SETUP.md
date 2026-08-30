# Google Drive Integration Setup

This guide explains how to set up the Google Drive API so that the backend can automatically sync annotated attendance photos to the cloud.

## Step 1: Enable the Google Drive API
1. Go to the [Google Cloud Console](https://console.cloud.google.com/).
2. Create a new project (or select an existing one).
3. In the left sidebar, navigate to **APIs & Services > Library**.
4. Search for **Google Drive API** and click **Enable**.

## Step 2: Configure the OAuth Consent Screen
1. Go to **APIs & Services > OAuth consent screen**.
2. Select **External** (or Internal if you are using a Google Workspace organization) and click **Create**.
3. Fill in the required fields (App Name, User Support Email, Developer Contact Information).
4. Click **Save and Continue** through the Scopes step (no need to add manual scopes here unless you want to).
5. Add your own email address as a **Test User** (if your app is in "Testing" mode) and click **Save and Continue**.

## Step 3: Generate Credentials (`client_secret.json`)
1. Go to **APIs & Services > Credentials**.
2. Click **Create Credentials** at the top and select **OAuth client ID**.
3. Choose **Desktop app** as the Application type.
4. Name it something like "Django Sync Script" and click **Create**.
5. Click **Download JSON** on the confirmation screen.
6. Rename the downloaded file exactly to **`client_secret.json`** and place it in the root folder of this backend project (the same folder as `manage.py`).

## Step 4: Create a Target Folder in Google Drive
1. Open your regular [Google Drive](https://drive.google.com/).
2. Create a new folder where you want the attendance images to be saved (e.g., "HSFAS_Media").
3. Open the folder and look at the URL in your browser. It will look like this:
   `https://drive.google.com/drive/folders/1F0hhDqN1I8rLoEJ-x9sT_sZ2jGlSkbmG`
4. Copy the long string of characters at the end—that is your Folder ID.

## Step 5: Update your `.env` File
1. Open the `.env` file in the root of your backend project.
2. Add your copied Folder ID like this:
   ```env
   GOOGLE_DRIVE_FOLDER_ID="your_copied_folder_id_here"
   ```

## Step 6: Generate your Access Token (`token.json`)
1. Open your terminal, activate your virtual environment, and run the sync command:
   ```bash
   python manage.py sync_to_drive
   ```
2. Because it is your first time running this, a browser window will automatically pop up asking you to sign in with your Google account.
3. Log in and grant the application permission to access your Google Drive. 
   *(Note: If you get a "Google hasn't verified this app" warning, click **Advanced** -> **Go to App Name (unsafe)**).*
4. Once authorized, the terminal will indicate success and a new **`token.json`** file will be automatically generated in your root directory. 

**Setup Complete!** 
From now on, running `python manage.py sync_to_drive` (or having a cron job run it) will silently upload all pending images in the background using the saved `token.json` file.

import os
import requests

API_URL = "http://127.0.0.1:8000/api/enrollments/"

GALLERY_FOLDER = "gallery"

VALID_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)


def enroll_student(roll_number, image_paths):
    files = []

    try:
        for image_path in image_paths:
            files.append(
                (
                    "images",
                    (
                        os.path.basename(image_path),
                        open(image_path, "rb"),
                        "image/jpeg"
                    )
                )
            )

        data = {
            "roll_number": roll_number
        }

        response = requests.post(
            API_URL,
            data=data,
            files=files,
            timeout=120
        )

        return response.status_code, response.text

    finally:
        for _, file_tuple in files:
            file_tuple[1].close()


def main():

    if not os.path.exists(GALLERY_FOLDER):
        print(f"Gallery folder not found: {GALLERY_FOLDER}")
        return

    total = 0
    success = 0
    failed = 0

    folders = sorted(os.listdir(GALLERY_FOLDER))

    for roll_number in folders:

        folder_path = os.path.join(
            GALLERY_FOLDER,
            roll_number
        )

        if not os.path.isdir(folder_path):
            continue

        images = []

        for file in os.listdir(folder_path):

            if file.lower().endswith(VALID_EXTENSIONS):

                images.append(
                    os.path.join(folder_path, file)
                )

        if len(images) == 0:
            print(f"[SKIP] {roll_number} : No images")
            continue

        if len(images) > 5:
            print(f"[INFO] {roll_number}: Using first 5 images")
            images = images[:5]

        print(f"Uploading {roll_number} ({len(images)} images)...")

        total += 1

        try:

            status_code, response = enroll_student(
                roll_number,
                images
            )

            if status_code == 201:
                success += 1
                print("   ✓ Success")
            else:
                failed += 1
                print(f"   ✗ Failed ({status_code})")
                print(response)

        except Exception as e:
            failed += 1
            print(f"   ✗ Error: {e}")

    print("\n==============================")
    print(f"Processed : {total}")
    print(f"Success   : {success}")
    print(f"Failed    : {failed}")
    print("==============================")


if __name__ == "__main__":
    main()
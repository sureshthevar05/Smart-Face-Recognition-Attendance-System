from django.shortcuts import render, redirect
from .forms import FaceUploadForm
from .models import FaceEmbeddingQueue, Student, FaceEmbedding, Attendance

# DRF imports
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.response import Response
from rest_framework import status

import json
from django.utils import timezone
from django.conf import settings

import os
import uuid
import cv2
import numpy as np


def upload_face(request):

    if request.method == "POST":

        form = FaceUploadForm(request.POST, request.FILES)

        if form.is_valid():

            student = form.cleaned_data["student"]

            for i in range(1, 6):

                image = form.cleaned_data.get(f"image{i}")

                if image:

                    FaceEmbeddingQueue.objects.create(
                        student=student,
                        image=image
                    )

            return redirect("success")

    else:
        form = FaceUploadForm()

    return render(
        request,
        "upload.html",
        {
            "form": form
        }
    )


@api_view(['POST'])
@parser_classes([MultiPartParser, FormParser])
def api_enrollments(request):
    """Enroll a student by roll_number with 1-5 images. Stores embeddings in FaceEmbedding.

    Expected multipart form-data:
    - roll_number: student's roll number (string)
    - images: one or more image files (use same field name for multiple files)
    """
    roll_number = request.data.get('roll_number')
    if not roll_number:
        return Response({'error': 'roll_number is required'}, status=status.HTTP_400_BAD_REQUEST)

    try:
        student = Student.objects.get(roll_number=roll_number)
    except Student.DoesNotExist:
        return Response({'error': 'student not found'}, status=status.HTTP_404_NOT_FOUND)

    images = request.FILES.getlist('images')
    if not images:
        return Response({'error': 'At least one image is required (field name "images")'}, status=status.HTTP_400_BAD_REQUEST)
    if len(images) > 5:
        return Response({'error': 'Maximum 5 images allowed'}, status=status.HTTP_400_BAD_REQUEST)

    try:
        from .ai_wrapper import ImageProcessor, Detector, Embedder, load_image_from_upload, extract_bbox, draw_detection
    except Exception as ex:
        return Response({'error': 'failed to initialize ai_engine', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    detector = Detector()
    embedder = Embedder()

    vectors = []
    for img in images:
        try:
            image_array = load_image_from_upload(img)
            image = ImageProcessor.load(image_array)
            detections, backend_faces = detector.detect(image)
            sdk_embeddings = embedder.embed(detections, backend_faces)
            # to validate the the embeeding
            for sdk_emb in sdk_embeddings:
                emb_vec = sdk_emb.embedding.values
                try:
                    vec_array = np.asarray(emb_vec, dtype=float)
                except Exception:
                    vec_array = np.asarray(list(emb_vec), dtype=float)

                if vec_array.ndim != 1:
                    vec_array = vec_array.flatten()

                if vec_array.size > 0:
                    vectors.append(vec_array)
        except Exception as ex:
            return Response({'error': 'processing failed for an image', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    if not vectors:
        return Response({'error': 'no valid face embeddings were generated'}, status=status.HTTP_400_BAD_REQUEST)

    try:
        stacked = np.stack(vectors)
        mean_vec = np.mean(stacked, axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm > 0:
            mean_vec = mean_vec / norm
        vec_list = mean_vec.tolist()
    except Exception as ex:
        return Response({'error': 'failed to aggregate embeddings', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    # Replace previous embeddings for this student with a single aggregated profile
    FaceEmbedding.objects.filter(student=student).delete()
    fe = FaceEmbedding.objects.create(student=student, embedding_vector=json.dumps(vec_list))

    return Response(
        {'created': [{'id': fe.embedding_id, 'student_id': student.student_id, 'embedding_count': len(vectors)}]},
        status=status.HTTP_201_CREATED
    )


@api_view(['POST'])
@parser_classes([MultiPartParser, FormParser])
def api_attendance(request):
    """Compute attendance from one or more classroom photos.

    Expected multipart form-data:
    - images: one or more classroom photo files
    - threshold: optional float similarity threshold (default 0.5)
    - debug: optional flag ('1'/'true'/'yes') to include diagnostics in the response
    Returns list of matched students with similarity scores + annotated image URLs.
    """
    image_files = request.FILES.getlist('images')

    if not image_files:
        return Response(
            {'error': 'images are required (field name "images")'},
            status=status.HTTP_400_BAD_REQUEST
        )

    if len(image_files) > 5:
        return Response(
            {'error': 'Maximum 5 images allowed'},
            status=status.HTTP_400_BAD_REQUEST
        )

    # threshold must exist before it's used in the detection loop below
    try:
        threshold = float(request.data.get('threshold', 0.5))
    except Exception:
        threshold = 0.5

    debug_mode = str(request.data.get('debug', '')).lower() in ('1', 'true', 'yes')
    diagnostics = {'num_detections': 0, 'faces': []} if debug_mode else None

    try:
        from .ai_wrapper import ImageProcessor, Detector, Embedder, load_image_from_upload, extract_bbox, draw_detection
    except Exception as ex:
        return Response({'error': 'failed to initialize ai_engine', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    students = Student.objects.all()

    # Build gallery for matching: list of (student_obj, mean_vector) — must exist
    # BEFORE we start processing images, since the detection loop uses it.
    numpy_gallery = []
    for s in students:
        embs = FaceEmbedding.objects.filter(student=s)
        if not embs.exists():
            continue
        vectors = []
        for e in embs:
            try:
                vec = np.array(json.loads(e.embedding_vector), dtype=float)
                vectors.append(vec)
            except Exception:
                continue
        if not vectors:
            continue
        # ensure all vectors same length for this student
        lengths = {v.shape[0] for v in vectors}
        if len(lengths) != 1:
            # skip student if stored embeddings have inconsistent sizes
            continue
        mean_vec = np.mean(np.stack(vectors), axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm > 0:
            mean_vec = mean_vec / norm
        numpy_gallery.append((s, mean_vec))

    if not numpy_gallery:
        return Response({'error': 'no enrolled embeddings available'}, status=status.HTTP_400_BAD_REQUEST)

    output_dir = os.path.join(settings.MEDIA_ROOT, "attendance_results")
    os.makedirs(output_dir, exist_ok=True)

    detector = Detector()
    embedder = Embedder()
    all_present_students = {}
    annotated_images = []
    count = 1
    try:
        for image_file in image_files:
            print("Image Processing:",count)
            

            image_array = load_image_from_upload(image_file)
            annotated_image = image_array.copy()
            image = ImageProcessor.load(image_array)

            detections, backend_faces = detector.detect(image)
            sdk_embeddings = embedder.embed(detections, backend_faces)

            if debug_mode and diagnostics is not None:
                diagnostics['num_detections'] += len(detections)

            for sdk_emb, det in zip(sdk_embeddings, detections):

                try:
                    q = np.asarray(sdk_emb.embedding.values, dtype=float)
                except Exception:
                    continue

                if q.ndim != 1:
                    q = q.flatten()

                qnorm = np.linalg.norm(q)
                if qnorm == 0:
                    continue
                q = q / qnorm

                best_score = -1.0
                best_student = None

                for student_obj, mean_vec in numpy_gallery:
                    if mean_vec.shape != q.shape:
                        continue
                    score = float(np.dot(q, mean_vec))
                    if score > best_score:
                        best_score = score
                        best_student = student_obj

                matched = best_student is not None and best_score >= threshold

                if matched:
                    label = f"{best_student.full_name} {best_score:.2f}"
                else:
                    label = f"Unknown {best_score:.2f}"

                try:
                    bbox = extract_bbox(det)
                except Exception:
                    bbox = None

                if bbox:
                    draw_detection(annotated_image, bbox, label, matched)

                if debug_mode and diagnostics is not None:
                    diagnostics['faces'].append({
                        'vector_len': int(q.shape[0]),
                        'best_score': float(best_score),
                        'best_student_id': str(best_student.student_id) if best_student is not None else None,
                        'matched': matched,
                    })

                if matched:
                    student_id = str(best_student.student_id)
                    if (
                        student_id not in all_present_students
                        or best_score > all_present_students[student_id]['similarity']
                    ):
                        all_present_students[student_id] = {
                            'person_id': student_id,
                            'display_name': best_student.full_name,
                            'similarity': best_score,
                            'student': best_student,
                        }

            # save this image's annotated result
            filename = f"{uuid.uuid4().hex}.jpg"
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
            annotated_images.append(
                request.build_absolute_uri(f"{settings.MEDIA_URL}attendance_results/{filename}")
            )
            print("Processed image",count)
            count += 1

    except Exception as ex:
        return Response({'error': 'failed to process classroom image', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    now = timezone.now()
    for match in all_present_students.values():
        student = match['student']
        Attendance.objects.update_or_create(
            student=student,
            date__date=now.date(),
            defaults={
                'present': True,
                'similarity': match['similarity'],
                'date': now,
            }
        )

    resp = {
        'present': [
            {
                'person_id': v['person_id'],
                'display_name': v['display_name'],
                'similarity': v['similarity'],
            }
            for v in all_present_students.values()
        ],
        'annotated_images': annotated_images,
    }

    if debug_mode and diagnostics is not None:
        resp['diagnostics'] = diagnostics
        resp['threshold'] = threshold
        resp['gallery'] = [
            {'student_id': s.student_id, 'num_embeddings': FaceEmbedding.objects.filter(student=s).count()}
            for s, _ in numpy_gallery
        ]

    return Response(resp, status=status.HTTP_200_OK)
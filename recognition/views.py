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

import os
import uuid
import cv2
from urllib.parse import urljoin


def upload_face(request):

    if request.method == "POST":

        form = FaceUploadForm(request.POST, request.FILES)

        if form.is_valid():

            student = form.cleaned_data["student"]


            for i in range(1,6):

                image = form.cleaned_data.get(
                    f"image{i}"
                )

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
            "form":form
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
        from .ai_wrapper import ImageProcessor, Detector, Embedder, load_image_from_upload,extract_bbox, draw_detection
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

            for sdk_emb in sdk_embeddings:
                emb_vec = sdk_emb.embedding.values
                try:
                    import numpy as _np
                    vec_array = _np.asarray(emb_vec, dtype=float)
                except Exception:
                    vec_array = _np.asarray(list(emb_vec), dtype=float)

                if vec_array.ndim != 1:
                    vec_array = vec_array.flatten()

                if vec_array.size > 0:
                    vectors.append(vec_array)
        except Exception as ex:
            return Response({'error': 'processing failed for an image', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    if not vectors:
        return Response({'error': 'no valid face embeddings were generated'}, status=status.HTTP_400_BAD_REQUEST)

    try:
        import numpy as np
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

    return Response({'created': [{'id': fe.embedding_id, 'student_id': student.student_id, 'embedding_count': len(vectors)}]}, status=status.HTTP_201_CREATED)



@api_view(['POST'])
@parser_classes([MultiPartParser, FormParser])
def api_attendance(request):
    """Compute attendance from a classroom photo.

    Expected multipart form-data:
    - image: classroom photo file
    Returns list of matched students with similarity scores.
    """
    image_file = request.FILES.get('image')
    if not image_file:
        return Response({'error': 'image file is required (field name "image")'}, status=status.HTTP_400_BAD_REQUEST)

    # Build gallery from stored embeddings: average embeddings per student
    try:
        from .ai_wrapper import ImageProcessor, Detector, Embedder, PersonProfile, EmbeddingVector, load_image_from_upload,extract_bbox, draw_detection
    except Exception as ex:
        return Response({'error': 'failed to initialize ai_engine', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    import numpy as np

    students = Student.objects.all()
    gallery = []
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
        mean_vec = np.mean(np.stack(vectors), axis=0)
        gallery.append(PersonProfile(person_id=str(s.student_id), display_name=s.full_name, embedding=EmbeddingVector(values=mean_vec)))

    if not gallery:
        return Response({'error': 'no enrolled embeddings available'}, status=status.HTTP_400_BAD_REQUEST)

    detector = Detector()
    embedder = Embedder()
    
    try:
        image_array = load_image_from_upload(image_file)

        annotated_image = image_array.copy()

        image = ImageProcessor.load(image_array)
        detections, backend_faces = detector.detect(image)
        sdk_embeddings = embedder.embed(detections, backend_faces)
    except Exception as ex:
        return Response({'error': 'failed to process classroom image', 'detail': str(ex)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    # Build numpy gallery for matching: list of (student_obj, mean_vector)
    import numpy as np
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
        # normalize
        norm = np.linalg.norm(mean_vec)
        if norm > 0:
            mean_vec = mean_vec / norm
        numpy_gallery.append((s, mean_vec))

    if not numpy_gallery:
        return Response({'error': 'no enrolled embeddings available'}, status=status.HTTP_400_BAD_REQUEST)

    present = []
    matched_students = {}
    # similarity threshold (optional param)
    try:
        threshold = float(request.data.get('threshold', 0.5))
    except Exception:
        threshold = 0.5

    # debug options
    from django.conf import settings
    import os
    debug_mode = str(request.data.get('debug', '')).lower() in ('1', 'true', 'yes')
    diagnostics = {'num_detections': 0, 'faces': []} if debug_mode else None

    # iterate both detections and embeddings to allow saving crops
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
                # skip incompatible sizes
                continue
            score = float(np.dot(q, mean_vec))
            if score > best_score:
                best_score = score
                best_student = student_obj

        try:
            bbox = extract_bbox(det)
        except Exception:
            bbox = None

        matched = (
            best_student is not None
            and best_score >= threshold
        )

        if matched:
            label = f"{best_student.full_name} {best_score:.2f}"
        else:
            label = f"Unknown {best_score:.2f}"

        if bbox is not None:
            draw_detection(
                annotated_image,
                bbox,
                label,
                matched
            )

        if debug_mode and diagnostics is not None:
            diagnostics['num_detections'] += 1
            face_diag = {'vector_len': int(getattr(q, 'shape', (0,))[0]), 'best_score': float(best_score), 'best_student_id': str(best_student.student_id) if best_student is not None else None, 'matched': (best_student is not None and best_score >= threshold)}
            # save crop
            try:
                bbox = None
                if hasattr(det, 'bounding_box'):
                    bbox = det.bounding_box
                elif hasattr(det, 'bbox'):
                    bbox = det.bbox
                if bbox is not None:
                    x, y, w, h = map(int, bbox)
                    img = getattr(Detector, '_last_image', None)
                    if img is not None:
                        crop = img[y:y+h, x:x+w]
                        debug_dir = os.path.join(settings.MEDIA_ROOT, 'debug_faces')
                        os.makedirs(debug_dir, exist_ok=True)
                        fname = f"face_{timezone.now().strftime('%Y%m%d%H%M%S%f')}_{diagnostics['num_detections']}.jpg"
                        fpath = os.path.join(debug_dir, fname)
                        try:
                            import cv2 as _cv2
                            _cv2.imwrite(fpath, crop)
                            face_diag['crop_path'] = fpath
                            if settings.DEBUG:
                                face_diag['crop_url'] = request.build_absolute_uri(settings.MEDIA_URL + 'debug_faces/' + fname)
                        except Exception:
                            pass
            except Exception:
                pass
            diagnostics['faces'].append(face_diag)

        if best_student is not None and best_score >= threshold:
            student_key = str(best_student.student_id)
            current_score = matched_students.get(student_key, {}).get('similarity', -1.0)
            if float(best_score) > current_score:
                matched_students[student_key] = {
                    'person_id': student_key,
                    'display_name': best_student.full_name,
                    'similarity': float(best_score),
                    'student': best_student,
                }
        # else: no match above threshold for this face

    for match in matched_students.values():
        best_overall_student = match['student']
        best_overall_score = match['similarity']
        now = timezone.now()
        # find existing attendance for the same student on the same day
        qs = Attendance.objects.filter(student=best_overall_student, date__date=now.date())
        if qs.exists():
            att = qs.first()
            att.present = True
            att.similarity = best_overall_score
            att.date = now
            att.save()
        else:
            Attendance.objects.create(student=best_overall_student, date=now, present=True, similarity=best_overall_score)

        present.append({
            'person_id': match['person_id'],
            'display_name': match['display_name'],
            'similarity': best_overall_score,
        })
    

    from django.conf import settings

    output_dir = os.path.join(
        settings.MEDIA_ROOT,
        "attendance_results"
    )

    os.makedirs(output_dir, exist_ok=True)

    filename = f"{uuid.uuid4().hex}.jpg"

    filepath = os.path.join(
        output_dir,
        filename
    )

    # Convert RGB -> BGR because OpenCV expects BGR
    cv2.imwrite(
        filepath,
        cv2.cvtColor(
            annotated_image,
            cv2.COLOR_RGB2BGR
        )
    )

    image_url = request.build_absolute_uri(
    f"{settings.MEDIA_URL}attendance_results/{filename}"

    )
    resp = {
    "present": present,
    "annotated_image": image_url,
    }
    if debug_mode and diagnostics is not None:
        resp['diagnostics'] = diagnostics
        resp['threshold'] = threshold
        resp['gallery'] = [{'student_id': s.student_id, 'num_embeddings': len(list(FaceEmbedding.objects.filter(student=s)))} for s, _ in numpy_gallery]

    return Response(resp, status=status.HTTP_200_OK)
"""Schema types for the ai_engine SDK interface."""


class FaceDetection:
    def __init__(self, bounding_box, landmarks=None, confidence=1.0):
        self.bounding_box = bounding_box
        self.landmarks = landmarks
        self.confidence = confidence


class EmbeddingVector:
    def __init__(self, values):
        self.values = values


class PersonProfile:
    def __init__(self, person_id, display_name, embedding):
        self.person_id = person_id
        self.display_name = display_name
        self.embedding = embedding


class FaceEmbedding:
    def __init__(self, detection, embedding):
        self.detection = detection
        self.embedding = embedding


class RecognitionResult:
    def __init__(self, face_embedding, matched, person, similarity):
        self.face_embedding = face_embedding
        self.matched = matched
        self.person = person
        self.similarity = similarity


__all__ = ["FaceDetection", "EmbeddingVector", "PersonProfile", "FaceEmbedding", "RecognitionResult"]
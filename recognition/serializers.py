from rest_framework import serializers
from .models import FaceEmbeddingQueue


class FaceUploadSerializer(serializers.ModelSerializer):

    class Meta:
        model = FaceEmbeddingQueue
        fields = [
            "student",
            "image"
        ]
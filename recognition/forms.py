from django import forms
from .models import Student


class FaceUploadForm(forms.Form):
    student = forms.ModelChoiceField(queryset=Student.objects.all())
    image1 = forms.ImageField(required=True)
    image2 = forms.ImageField(required=False)
    image3 = forms.ImageField(required=False)
    image4 = forms.ImageField(required=False)
    image5 = forms.ImageField(required=False)

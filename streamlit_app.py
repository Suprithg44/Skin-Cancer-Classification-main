import streamlit as st
from streamlit_option_menu import option_menu
#from tf.keras.model import load_model
#import cv2

#import os

import numpy as np

#import pickle
import base64
import tensorflow as tf

from tensorflow.keras import layers

from tensorflow.keras import models,utils

import pandas as pd

from tensorflow.keras.models import load_model

from tensorflow.keras.preprocessing.image import load_img,img_to_array

from tensorflow.python.keras import utils

import base64
from fpdf import FPDF
from PIL import Image

model1 = load_model('model_EfficientNetV2B0.h5')
model2 = load_model('model_EfficientNetV2B1.h5')
model3 = load_model('model_EfficientNetV2S.h5')

def load_image(image): # here image is file name
  #img = load_img(image, target_size=(256,256))

  img = img_to_array(image)

  img= tf.image.resize(img,(224,224))

  img = np.expand_dims(img,axis = 0)


  return img

def get_base64(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

#functions

def set_background(png_file):
    bin_str = get_base64(png_file)
    page_bg_img = '''
    <style>
    .stApp {
    background-image: url("data:image/png;base64,%s");
    background-position: center;
    background-size: cover;
    }
    </style>
    ''' % bin_str
    st.markdown(page_bg_img, unsafe_allow_html=True)
set_background('.\images\\background.jpg')




def detect_skin_cancer(model_type, image):
    img = load_image(image)
    class_dict = {0:'AKIEC',  1: 'BCC', 2:'BKL', 3:'DF', 4:'MEL', 6:'VASC'}
    predictions = []

    if model_type == 'EfficientV2B0':
        predictions.append(model1.predict(img))
    elif model_type == 'EfficientV2B1':
        predictions.append(model2.predict(img))
    else:
        predictions.append(model3.predict(img))

    ensemble_prediction = np.mean(predictions, axis=0)  # Ensemble predictions from all models
    
    weighted_prediction = np.zeros_like(ensemble_prediction)

    # Calculate weights based on confidence scores
    for pred in predictions:
        confidence = np.max(pred)
        weight = confidence / sum(np.max(p) for p in predictions)
        weighted_prediction += pred * weight

    # Find the class with the highest weighted prediction
    predict = np.argmax(weighted_prediction)
    confidence = weighted_prediction[0][predict]

    if confidence < 0.45:  # Adjust this threshold as needed
        st.text("Normal Skin")
        return "Normal Skin"
    else:
        st.text(class_dict[predict])
        return class_dict[predict]






def generate_prediction(name, age, gender, contact,image):
  from PIL import Image
  uploaded_image = image
  #uploaded_image = st.file_uploader("Upload an Image")

  # text over upload button "Upload an Image"

  if uploaded_image:

      # display the image

      display_image = Image.open(uploaded_image)

      st.image(display_image)
      model_type = st.radio("Choose a classifier",
      ["***EfficientV2B0***", "***EfficientV2B1***", "***EfficientV2S***"],horizontal =True)
      if model_type:
        detect_button = st.button('Classify')
        if detect_button:
          prediction=detect_skin_cancer(model_type,display_image)
          pdf_data = generate_pdf(name, age, gender, contact, Image.open(uploaded_image), prediction)
          href = f'<a href="data:application/pdf;base64,{base64.b64encode(pdf_data).decode()}" download="skin_cancer_report.pdf">Download Report</a>'
          st.markdown(href, unsafe_allow_html=True)



def generate_pdf(name, age, gender, contact, uploaded_image, prediction):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_draw_color(0, 0, 0)
    pdf.set_line_width(1)
    pdf.rect(5.0, 5.0, 200.0, 287.0, 'D')
    pdf.set_font('Times', 'B', 24)
    pdf.cell(200, 20, 'Skin Cancer Detection Report', 0, 1, 'C')
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(200, 10, 'Patient Details', 0, 1)
    pdf.set_font('Arial', '', 12)
    pdf.cell(200, 10, f'Name: {name}', 0, 1)
    pdf.cell(200, 10, f'Age: {age}', 0, 1)
    pdf.cell(200, 10, f'Gender: {gender}', 0, 1)
    pdf.cell(200, 10, f'Contact: {contact}', 0, 1)
    pdf.ln(0.15)

    # Add the image to the PDF
    uploaded_image_path = "uploaded_image.png"
    uploaded_image.save(uploaded_image_path)
    pdf.cell(200, 20, 'Uploaded Image:', 0, 1)
    pdf.image(uploaded_image_path, x=40, y=80, w=50,h=50)
    pdf.ln(0.15)
    pdf.ln(10.0)
    pdf.ln(10.0)
    pdf.ln(10.15)
    pdf.ln(10.15)
    pdf.ln(1.15)
    pdf.ln(1.15)
    pdf.ln(1.15)

    pdf.cell(200, 10, 'Prediction:', 0, 1)
    pdf.cell(200, 10, f'Prediction: {prediction}', 0, 1)
    pdf.ln(10)

    if prediction != "Normal Skin":
        pdf.cell(200, 10, 'Precautions:', 0, 1)
        precautions = [
            "1. Avoid direct sunlight between 10 a.m. and 4 p.m.",
            "2. Wear protective clothing, such as long-sleeved shirts and wide-brimmed hats.",
            "3. Use sunscreen with a high SPF regularly.",
            "4. Perform self-examinations regularly and consult a dermatologist if you notice any changes in your skin.",
            "5. Avoid tanning beds and sunlamps.",
            "6. Stay hydrated by drinking plenty of water.",
            "7. Eat a balanced diet rich in fruits and vegetables.",
            "8. Quit smoking and avoid exposure to secondhand smoke."
        ]
        for precaution in precautions:
            pdf.multi_cell(190, 10, precaution, 0, 1, 'L')
            pdf.ln(1)
    else:
        pdf.cell(200, 10, 'No specific precautions for normal skin.', 0, 1)

    return pdf.output(dest="S").encode("latin-1")

#side bar to show options
with st.sidebar:
    selected = option_menu("Main Menu", ["Home", 'Detector'],
        icons=['house', 'thermometer'], menu_icon="cast",
         default_index=0)
    selected

if selected == 'Home':
  st.text_area('Skin cancer occurs when skin cells are damaged, for example, by overexposure toultraviolet (UV) radiation from the sun.')


if selected == 'Detector':
  st.title('Skin Cancer Classification')
  name = st.text_input('Name')
  age = st.number_input('Age', min_value=1, max_value=150, value=40)
  gender = st.radio('Gender', ('Male', 'Female', 'Other'))
  contact = st.text_input('Contact Number', value='', key='contact')
  uploaded_image = st.file_uploader("Upload an Image")
  generate_prediction(name, age, gender, contact, uploaded_image)

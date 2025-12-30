import tkinter as tk
from tkinter import Message, Text
import cv2
import os
import shutil
import csv
import numpy as np
from PIL import Image, ImageTk
import pandas as pd
import datetime
import time
import tkinter.ttk as ttk
import tkinter.font as font
from pathlib import Path

window = tk.Tk()
window.title("Face_Recogniser")
window.configure(background='white')
window.grid_rowconfigure(0, weight=1)
window.grid_columnconfigure(0, weight=1)
message = tk.Label(
    window, text="Face-Recognition-System",
    bg="green", fg="white", width=50,
    height=3, font=('times', 30, 'bold'))

message.place(x=200, y=20)

lbl = tk.Label(window, text="No.",
               width=20, height=2, fg="green",
               bg="white", font=('times', 15, ' bold '))
lbl.place(x=400, y=200)

txt = tk.Entry(window,
               width=20, bg="white",
               fg="green", font=('times', 15, ' bold '))
txt.place(x=700, y=215)

lbl2 = tk.Label(window, text="Name",
                width=20, fg="green", bg="white",
                height=2, font=('times', 15, ' bold '))
lbl2.place(x=400, y=300)

txt2 = tk.Entry(window, width=20,
                bg="white", fg="green",
                font=('times', 15, ' bold '))
txt2.place(x=700, y=315)

# Ensure expected folders exist
for d in ("TrainingImage", "TrainingImageLabel", "ImagesUnknown", "UserDetails"):
    os.makedirs(d, exist_ok=True)

# The function below is used for checking
# whether the text below is number or not ?


def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        pass

    try:
        import unicodedata
        unicodedata.numeric(s)
        return True
    except (TypeError, ValueError):
        pass

    return False
# Take Images is a function used for creating
# the sample of the images which is used for
# training the model. It takes 60 Images of
# every new user.


def TakeImages():

    # Both ID and Name is used for recognising the Image
    Id = (txt.get())
    name = (txt2.get())

    # Checking if the ID is numeric and name is Alphabetical
    if(is_number(Id) and name.isalpha()):
        # Opening the primary camera if you want to access
        # the secondary camera you can mention the number
        # as 1 inside the parenthesis
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            message.configure(text="Cannot open camera. Check camera index and permissions.")
            return
        # Specifying the path to haarcascade file (use os.path.join to avoid escape issues)
        harcascadePath = os.path.join("data", "haarcascade_frontalface_default.xml")
        # Creating the classifier based on the haarcascade file.
        detector = cv2.CascadeClassifier(harcascadePath)
        # Initializing the sample number(No. of images) as 0
        sampleNum = 0
        while(True):
            # Reading the video captures by camera frame by frame
            ret, img = cam.read()
            if not ret:
                # Could not read frame
                message.configure(text="Failed to read from camera. Stopping capture.")
                break
            # Converting the image into grayscale as most of
            # the processing is done in gray scale format
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # It converts the images in different sizes
            # (decreases by 1.3 times) and 5 specifies the
            # number of times scaling happens
            faces = detector.detectMultiScale(gray, 1.3, 5)

            # For creating a rectangle around the image
            for (x, y, w, h) in faces:
                # Specifying the coordinates of the image as well
                # as color and thickness of the rectangle.
                # incrementing sample number for each image
                cv2.rectangle(img, (x, y), (
                    x + w, y + h), (255, 0, 0), 2)
                sampleNum = sampleNum + 1
                # saving the captured face in the dataset folder
                # TrainingImage as the image needs to be trained
                # are saved in this folder
                # Build a safe filename and save in TrainingImage
                fname = os.path.join("TrainingImage", f"{name}.{Id}.{sampleNum}.jpg")
                cv2.imwrite(fname, gray[y:y + h, x:x + w])
                # display the frame that has been captured
                # and drawn rectangle around it.
                cv2.imshow('frame', img)
            # wait for 100 milliseconds
            if cv2.waitKey(100) & 0xFF == ord('q'):
                break
            # break if the sample number is more than 60
            elif sampleNum > 60:
                break
        # releasing the resources
        cam.release()
        # closing all the windows
        cv2.destroyAllWindows()
        # Displaying message for the user
        res = "Images Saved for ID : " + Id + " Name : " + name
        # Creating the entry for the user in a csv file
        row = [Id, name]
        csv_path = os.path.join(os.getcwd(), 'file.csv')
        with open(csv_path, 'a+', newline='') as csvFile:
            writer = csv.writer(csvFile)
            # Entry of the row in csv file
            writer.writerow(row)
        message.configure(text=res)
    else:
        if(is_number(Id)):
            res = "Enter Alphabetical Name"
            message.configure(text=res)
        if(name.isalpha()):
            res = "Enter Numeric Id"
            message.configure(text=res)

# Training the images saved in training image folder


def TrainImages():
    # Local Binary Pattern Histogram is an Face Recognizer
    # algorithm inside OpenCV module used for training the image dataset
    # LBPHFaceRecognizer requires opencv-contrib (cv2.face). Provide a clear error if missing.
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
    except Exception as e:
        message.configure(text="OpenCV 'face' module not found. Install opencv-contrib-python.")
        raise
    # Specifying the path for HaarCascade file
    harcascadePath = os.path.join("data", "haarcascade_frontalface_default.xml")
    # creating detector for faces
    detector = cv2.CascadeClassifier(harcascadePath)
    # Saving the detected faces in variables
    faces, Id = getImagesAndLabels("TrainingImage")
    if len(faces) == 0:
        message.configure(text="No training images found in TrainingImage/. Capture samples first.")
        return
    # Saving the trained faces and their respective ID's
    # in a model named as "trainer.yml".
    recognizer.train(faces, np.array(Id))
    recognizer.save(os.path.join("TrainingImageLabel", "Trainer.yml"))
    # Displaying the message
    res = "Image Trained"
    message.configure(text=res)


def getImagesAndLabels(path):
    # get the path of all the files in the folder
    imagePaths = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    faces = []
    # creating empty ID list
    Ids = []
    # now looping through all the image paths and loading the
    # Ids and the images saved in the folder
    for imagePath in imagePaths:
        # loading the image and converting it to gray scale
        pilImage = Image.open(imagePath).convert('L')
        # Now we are converting the PIL image into numpy array
        imageNp = np.array(pilImage, 'uint8')
        # getting the Id from the image
        try:
            Id = int(os.path.split(imagePath)[-1].split(".")[1])
        except Exception:
            # skip files that don't follow expected naming
            continue
        # extract the face from the training image sample
        faces.append(imageNp)
        Ids.append(Id)
    return faces, Ids
# For testing phase


def TrackImages():
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
    except Exception:
        message.configure(text="OpenCV 'face' module not found. Install opencv-contrib-python.")
        raise
    # Reading the trained model
    recognizer.read(os.path.join("TrainingImageLabel", "Trainer.yml"))
    harcascadePath = os.path.join("data", "haarcascade_frontalface_default.xml")
    faceCascade = cv2.CascadeClassifier(harcascadePath)
    # getting the name from UserDetails/UserDetails.csv
    user_details_path = os.path.join("UserDetails", "UserDetails.csv")
    if os.path.exists(user_details_path):
        df = pd.read_csv(user_details_path)
    else:
        df = pd.DataFrame(columns=["Id", "Name"])
    cam = cv2.VideoCapture(0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    while True:
        ret, im = cam.read()
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, 1.2, 5)
        for(x, y, w, h) in faces:
            cv2.rectangle(im, (x, y), (x + w, y + h), (225, 0, 0), 2)
            Id, conf = recognizer.predict(gray[y:y + h, x:x + w])
            if(conf < 50):
                aa = df.loc[df['Id'] == Id]['Name'].values
                name = aa[0] if len(aa) > 0 else ''
                tt = f"{Id}-{name}" if name else str(Id)
            else:
                Id = 'Unknown'
                tt = str(Id)
            if(conf > 75):
                os.makedirs("ImagesUnknown", exist_ok=True)
                noOfFile = len([n for n in os.listdir("ImagesUnknown") if n.lower().endswith(('.png', '.jpg', '.jpeg'))]) + 1
                unknown_path = os.path.join("ImagesUnknown", f"Image{noOfFile}.jpg")
                cv2.imwrite(unknown_path, im[y:y + h, x:x + w])
            cv2.putText(im, str(tt), (x, y + h),
                        font, 1, (255, 255, 255), 2)
        cv2.imshow('im', im)
        if (cv2.waitKey(1) == ord('q')):
            break
    cam.release()
    cv2.destroyAllWindows()


takeImg = tk.Button(window, text="Sample",
                    command=TakeImages, fg="white", bg="green",
                    width=20, height=3, activebackground="Red",
                    font=('times', 15, ' bold '))
takeImg.place(x=200, y=500)
trainImg = tk.Button(window, text="Training",
                     command=TrainImages, fg="white", bg="green",
                     width=20, height=3, activebackground="Red",
                     font=('times', 15, ' bold '))
trainImg.place(x=500, y=500)
trackImg = tk.Button(window, text="Testing",
                     command=TrackImages, fg="white", bg="green",
                     width=20, height=3, activebackground="Red",
                     font=('times', 15, ' bold '))
trackImg.place(x=800, y=500)
quitWindow = tk.Button(window, text="Quit",
                       command=window.destroy, fg="white", bg="green",
                       width=20, height=3, activebackground="Red",
                       font=('times', 15, ' bold '))
quitWindow.place(x=1100, y=500)


window.mainloop()
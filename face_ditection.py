import cv2 as cv
import numpy as np

img = cv.imread('dataset_folder/Prabhas_by_Gage_Skidmore.jpg')
gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
cv.imshow('gray',gray)
haarr_cascade = cv.CascadeClassifier("harrface.xml")
face_rect=haarr_cascade.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=6)
print(f"no of face detected is {len(face_rect)}")
for (x,y,w,z) in face_rect:
    cv.rectangle(img,(x,y),(x+w,y+z),(0,225,0),thickness=2)
cv.imshow("detected facecs",img)
cv.waitKey(0)
import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np


def highlightFace(Net, frame, conf_threshold=0.7):
    Frameopencvdnn = frame.copy()
    Frameheight = frame.shape[0]
    Framewidth = frame.shape[1]
    blob = cv2.dnn.blobFromImage(Frameopencvdnn,1.0,(300,300),[104,117,123],True,False)
    Net.setInput(blob)
    detection = Net.forward()
    faceboxes = []
    for i in range(detection.shape[2]):
        confidence = detection[0,0,i,2]
        if confidence>conf_threshold:
            x1 = int(detection[0,0,i,3]*Framewidth)
            x2 =int(detection[0,0,i,5]*Framewidth)
            y1 =int(detection[0,0,i,4]*Frameheight)
            y2 = int(detection[0,0,i,6]*Frameheight)
            faceboxes.append([x1,y1,x2,y2])
            cv2.rectangle(Frameopencvdnn,(x1,y1),(x2,y2),(0,255,0),int(round(Frameheight/150)),8)
    return Frameopencvdnn,faceboxes


def getFaceCrop(frame, facebox, padding_ratio=0.2):
    x1, y1, x2, y2 = facebox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    padding_x = int(width * padding_ratio)
    padding_y = int(height * padding_ratio)
    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)
    x2 = min(frame.shape[1], x2 + padding_x)
    y2 = min(frame.shape[0], y2 + padding_y)
    return frame[y1:y2, x1:x2]


def softmax(values):
    values = np.asarray(values, dtype=float)
    values -= values.max()
    probabilities = np.exp(values)
    return probabilities / probabilities.sum()


def estimateAge(probabilities):
    age_ranges = [
        (0, 2),
        (4, 6),
        (8, 12),
        (15, 20),
        (25, 32),
        (38, 43),
        (48, 53),
        (60, 100),
    ]
    top_indices = np.argsort(probabilities)[-2:][::-1]
    top_probabilities = probabilities[top_indices]
    top_probabilities /= top_probabilities.sum()
    midpoints = np.array([
        (age_ranges[index][0] + age_ranges[index][1]) / 2
        for index in top_indices
    ])
    estimated_age = round(float(np.dot(top_probabilities, midpoints)))
    range_start = min(age_ranges[index][0] for index in top_indices)
    range_end = max(age_ranges[index][1] for index in top_indices)
    return estimated_age, range_start, range_end, float(probabilities[top_indices[0]])


parser = argparse.ArgumentParser()
parser.add_argument('--image')
parser.add_argument(
    '--age-smoothing-window',
    type=int,
    default=15,
    help='Number of frames used to stabilize the age estimate',
)
args = parser.parse_args()
model_dir = Path(__file__).resolve().parent
faceproto = model_dir / "deploy.prototxt"
facemodule = model_dir / "res10_300x300_ssd_iter_140000.caffemodel"
ageproto = model_dir / "age_deploy.prototxt"
agemodule = model_dir / "age_net.caffemodel"
genderproto = model_dir / "gender_deploy.prototxt"
gendermodule = model_dir / "gender_net.caffemodel"
required_models = [
    faceproto,
    facemodule,
    ageproto,
    agemodule,
    genderproto,
    gendermodule,
]
missing_models = [path.name for path in required_models if not path.is_file()]
if missing_models:
    raise FileNotFoundError(
        "Missing model file(s): "
        + ", ".join(missing_models)
        + f"\nExpected them in: {model_dir}"
    )
MODEL_MEAN_VALUES=(78.4263377603, 87.7689143744, 114.895847746)
ageList=['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
genderList=['Male','Female']
facenet = cv2.dnn.readNet(str(facemodule), str(faceproto))
agenet = cv2.dnn.readNet(str(agemodule), str(ageproto))
gendernet = cv2.dnn.readNet(str(gendermodule), str(genderproto))
video = cv2.VideoCapture(args.image if args.image else 0)
age_history = deque(maxlen=max(1, args.age_smoothing_window))
last_age_label = None
while cv2.waitKey(1)<0:
    hasFrame, Frame = video.read()
    if not hasFrame:
        cv2.waitKey()
        break
    resultimg,faceboxes = highlightFace(facenet,Frame)
    if not faceboxes:
        print("No face detected")
    for facebox in faceboxes:
        face = getFaceCrop(Frame, facebox)
        if face.size == 0:
            continue
        blob = cv2.dnn.blobFromImage(face,1.0,(227,227),MODEL_MEAN_VALUES,swapRB = False)
        gendernet.setInput(blob)    
        genderpredict = gendernet.forward()
        gender = genderList[genderpredict[0].argmax()]
        print(F'gendercolon{gender}')
        agenet.setInput(blob)
        agepredict = agenet.forward()
        ageprobabilities = softmax(agepredict[0])
        estimated_age, range_start, range_end, ageconfidence = estimateAge(ageprobabilities)
        age_history.append((estimated_age, range_start, range_end))
        stable_values = np.median(np.asarray(age_history), axis=0)
        stable_age = int(round(stable_values[0]))
        stable_start = int(round(stable_values[1]))
        stable_end = int(round(stable_values[2]))
        age = f"{stable_start}-{stable_end}"
        if age != last_age_label:
            print(F'age: {age} | model confidence: {ageconfidence:.0%}')
            last_age_label = age
        cv2.putText(resultimg,F'{gender}, age: {age}',(facebox[0],facebox[1]-10),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,255),2,cv2.LINE_AA)
        cv2.imshow('age and gender', resultimg)
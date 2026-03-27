import cv2

# нейросети
face = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# основное изображение
img = cv2.imread("image.jpg")

# маска (например очки)
mask = cv2.imread("mask.png")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

faces = face.detectMultiScale(gray, 1.3, 5)

for (x, y, w, h) in faces:
    roi_gray = gray[y:y+h, x:x+w]
    roi_color = img[y:y+h, x:x+w]

    eyes = eye.detectMultiScale(roi_gray)

    for (ex, ey, ew, eh) in eyes:
        # изменяем размер маски под глаза
        resized_mask = cv2.resize(mask, (ew, eh))

        # накладываем маску
        roi_color[ey:ey+eh, ex:ex+ew] = resized_mask

cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
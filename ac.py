import cv2
import numpy as np
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()
shape_x, shap_y, shape_size = 200, 200, 50
while True:
  ret, frame = cap.read()
  if not ret:
    print("Can't receive frame (stream end?). Exiting ...")
    break
  hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
  lower_skin = np.array([0, 20, 70], dtype=np.uint8)
  upper_skin = np.array([20, 255, 255], dtype=np.uint8)
  mask = cv2.inRange(hsv, lower_skin, upper_skin)
  result = cv2.bitwise_and(frame,frame, mask= mask)
  contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
  if contours:
    max_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(max_contour) > 500:
      x, y, w, h = cv2.boundingRect(max_contour)
      cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
      center_y = int(x + w / 2)
      center_x = int(y + h / 2)
      cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
      shape_x = center_x
      shape_y = center_y
  cv2.circle(frame, (shape_x, shape_y), shape_size, (255, 0, 0), -1)
  cv2.imshow(' original frame', frame)
  cv2.imshow("filtered frame", result)
  if cv2.waitKey(1) == ord('q'):
    break
cap.release()
cv2.destroyAllWindows()
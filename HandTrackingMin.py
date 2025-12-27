import cv2
import mediapipe as mp
import time

cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

pTime = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            for id,lm in enumerate(handLms.landmark):
                # print(id,lm)
                h,w,c=img.shape
                cx,cy=int(lm.x*w),int(lm.y*h)
                print(id,cx,cy)
                # if id==4:
                    # cv2.circle(img,(cx,cy),25,(255,0,255),cv2.FILLED)
                cv2.circle(img,(cx,cy),12,(255,0,255),cv2.FILLED)

            mpDraw.draw_landmarks(
                img,
                handLms,
                mpHands.HAND_CONNECTIONS,
                # mpDraw.DrawingSpec(),                     
                # mpDraw.DrawingSpec(color=(0, 255, 0), thickness=2)
            )

    #  FPS CALCULATION
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    #  FPS DRAW
    cv2.putText(
        img,
        f"FPS: {int(fps)}",
        (10, 70),
        cv2.FONT_HERSHEY_PLAIN,
        3,
        (255, 0, 255),
        3
    )

    # cv2.putText(
    #     img,
    #     "HEHEHEH",
    #     (0,130),
    #     cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
    #     2,
    #     (255,0,255),
    #     2
    # )


    cv2.imshow("Image", img)


    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

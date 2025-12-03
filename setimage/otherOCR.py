import cv2
import numpy as np
from paddleocr import PaddleOCR

ocr = PaddleOCR(lang='korean')


cap = cv2.VideoCapture(0)  # 웹캠으로 영상 캡처
if not cap.isOpened():
    print("❌ 웹캠을 열 수 없습니다.")
    exit()

print("✅ 웹캠 시작! 'q' 키로 종료")


while True:
    ret, frame = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = ocr.ocr(img_rgb)
    print(result)
    boxes_texts = []

    # ...기존 코드 생략...
    boxes_texts = []
    for line in result[0]:
        if isinstance(line, (list, tuple)) and len(line) > 1:
            box = line[0]
            text_info = line[1]
            if isinstance(text_info, (tuple, list)) and len(text_info) >= 2:
                text = text_info[0]
                conf = text_info[1]
                boxes_texts.append((box, text, conf))

    def box_area(box):
        return cv2.contourArea(np.array(box).astype(np.int32))

    if boxes_texts:
        max_box, max_text, max_conf = max(boxes_texts, key=lambda x: box_area(x[0]))
        pts = np.array(max_box).astype(int)
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
        pos = tuple(pts[0])
        cv2.putText(frame, max_text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        conf_pos = (pos[0], pos[1] + 30)
        cv2.putText(frame, f'{max_conf:.2f}', conf_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        print(f'약이름 : {max_text}')
    cv2.imshow('PaddleOCR Real-Time Korean', frame)

    for line in result[0]:
        if isinstance(line, (list, tuple)) and len(line) > 1:
            box = line[0]
            text_info = line[1]
            if isinstance(text_info, (tuple, list)) and len(text_info) >= 2:
                text = text_info[0]
                conf = text_info[1]
                boxes_texts.append((box, text, conf))
        # dict는 무시함


    # if result and len(result[0]) > 0:
    #     for line in result[0]:
    #         box = line[0]
    #         text_info = line[1]
    #         if isinstance(text_info, (tuple, list)) and len(text_info) >= 2:
    #             text = text_info[0]
    #             conf = text_info[1]
    #             if conf > 0.4: # 신뢰도 필터링
    #                 boxes_texts.append((box, text, conf))

    for box, text, conf in boxes_texts:
        pts = np.array(box).astype(int)
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        pos = tuple(pts[0])
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        conf_pos = (pos[0], pos[1] + 30)
        cv2.putText(frame, f'{conf:.2f}', conf_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    cv2.imshow('PaddleOCR Real-Time Korean', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("프로그램 종료")




# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # BGR 이미지를 RGB로 변환 (PaddleOCR 입력 요구)
#     img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

#     # OCR 실행

#     result = ocr.predict(img_rgb)


#     for line in result[0]:
#         box = line[0]
#         text_info = line[1]
#         if isinstance(text_info, (tuple, list)) and len(text_info) >= 2:
#             text = text_info[0]
#             conf = text_info[1]
#             # 신뢰도 필터 등 추가 작업
#         else:
#             continue
#     # result = ocr.ocr(img_rgb)
#     # boxes_texts = []
#     # for line in result[0]:
#     #     box, (text, conf) = line
#         if conf > 0.4:  # 신뢰도 필터링
#             boxes_texts.append((box, text, conf))
#         # 필요하면 print(box, text, conf)
#         # if conf > 0.4:
#         #     # 바운딩 박스/텍스트/신뢰도 활용

#     # 바운딩 박스 & 텍스트 표시
#     for box, text, conf in boxes_texts:
#         pts = np.array(box).astype(int)
#         cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
#         # 텍스트 위치: 첫 꼭지점 기준 표시
#         pos = tuple(pts[0])
#         cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
#         # 신뢰도 숫자 표시
#         conf_pos = (pos[0], pos[1] + 30)
#         cv2.putText(frame, f'{conf:.2f}', conf_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

#     cv2.imshow('PaddleOCR Real-Time Korean', frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()
# print("프로그램 종료")

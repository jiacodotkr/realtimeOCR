import os
# Qt 플러그인 문제 해결 (맨 처음에 설정)
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont
import time

# ===== 설정 =====
CAMERA_ID = 0  # 웹캠 번호 (기본값: 0)
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
OCR_INTERVAL = 5  # 5 프레임마다 OCR 실행 (성능 최적화)
CONFIDENCE_THRESHOLD = 0.5  # 신뢰도 임계값
FONT_PATH = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"

# ===== PaddleOCR 초기화 =====
print("PaddleOCR 초기화 중...")
ocr = PaddleOCR(
    lang='korean',
    device='cpu'
)
print("초기화 완료!")

# ===== 웹캠 열기 =====
print(f"웹캠 {CAMERA_ID} 열기 시도...")
cap = cv2.VideoCapture(CAMERA_ID)

if not cap.isOpened():
    print(f"오류: 웹캠 {CAMERA_ID}를 열 수 없습니다.")
    print("다른 번호를 시도하거나 웹캠 연결을 확인하세요.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
print(f"웹캠 열림 성공! 해상도: {int(actual_width)}x{int(actual_height)}")
print("=" * 60)
print("조작 방법:")
print("  - 'q' 또는 ESC: 프로그램 종료")
print("  - 's': 현재 화면 스크린샷 저장")
print("=" * 60)

# ===== 변수 초기화 =====
frame_count = 0
last_ocr_result = None
prev_time = time.time()
ocr_text_list = []  # 인식된 텍스트 저장

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("경고: 프레임을 읽을 수 없습니다.")
            time.sleep(0.1)
            continue
        
        frame_count += 1
        display_frame = frame.copy()
        
        # OCR 실행 (지정된 간격마다)
        if frame_count % OCR_INTERVAL == 0:
            print(f"\n[프레임 {frame_count}] OCR 실행 중...", end=" ")
            
            # RGB로 변환
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            try:
                # OCR 수행
                result = ocr.predict(frame_rgb)
                
                # 결과 확인
                if result and isinstance(result, list):
                    last_ocr_result = result
                    ocr_text_list = []  # 리스트 초기화
                    
                    # 텍스트 추출
                    text_count = 0
                    for res in result:
                        if isinstance(res, list):
                            for item in res:
                                if isinstance(item, (list, tuple)) and len(item) >= 2:
                                    text_info = item[1]
                                    if isinstance(text_info, (list, tuple)):
                                        text = text_info[0] if len(text_info) > 0 else ""
                                        score = text_info[1] if len(text_info) > 1 else 0.0
                                    else:
                                        text = str(text_info)
                                        score = 1.0
                                    
                                    if text and score > CONFIDENCE_THRESHOLD:
                                        ocr_text_list.append((text, score))
                                        text_count += 1
                    
                    if text_count > 0:
                        print(f"✓ {text_count}개 텍스트 인식됨")
                        print("인식된 텍스트:")
                        for idx, (text, score) in enumerate(ocr_text_list, 1):
                            print(f"  {idx}. [{score:.2f}] {text}")
                    else:
                        print("텍스트 없음")
                else:
                    print("결과 없음")
                    
            except Exception as e:
                print(f"오류: {e}")
                last_ocr_result = None
        
        # 마지막 OCR 결과 시각화
        if last_ocr_result:
            # PIL로 변환 (한글 폰트 사용)
            frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            image_pil = Image.fromarray(frame_rgb)
            draw = ImageDraw.Draw(image_pil)
            
            # 폰트 크기 설정
            base_font_size = max(int(frame.shape[0] * 0.03), 24)
            try:
                font = ImageFont.truetype(FONT_PATH, base_font_size)
            except:
                font = ImageFont.load_default()
                print("경고: 한글 폰트를 로드할 수 없습니다. 기본 폰트 사용")
            
            # 결과 순회
            for res in last_ocr_result:
                if isinstance(res, list):
                    for item in res:
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            bbox_coords = item[0]
                            text_info = item[1]
                            
                            # 텍스트와 신뢰도 추출
                            if isinstance(text_info, (list, tuple)):
                                text = text_info[0] if len(text_info) > 0 else ""
                                score = text_info[1] if len(text_info) > 1 else 1.0
                            else:
                                text = str(text_info)
                                score = 1.0
                            
                            if score > CONFIDENCE_THRESHOLD:
                                bbox = np.array(bbox_coords, dtype=np.int32)
                                
                                # Bounding Box 그리기 (빨간색)
                                draw.polygon([tuple(point) for point in bbox], 
                                           outline="red", width=3)
                                
                                # 텍스트 배경 (가독성 향상)
                                x, y = bbox[0]
                                text_display = f"{text}"
                                
                                # 텍스트 크기 계산
                                bbox_text = draw.textbbox((x, y - base_font_size - 10), 
                                                         text_display, font=font)
                                
                                # 반투명 배경 그리기
                                draw.rectangle(bbox_text, fill=(0, 0, 0, 180))
                                
                                # 텍스트 출력 (노란색)
                                draw.text((x, y - base_font_size - 10), 
                                        text_display, 
                                        font=font, fill=(255, 255, 0))
            
            # PIL 이미지를 OpenCV로 변환
            display_frame = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        
        # FPS 계산
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        # 정보 표시
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        cv2.putText(display_frame, f"Texts: {len(ocr_text_list)}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        cv2.putText(display_frame, "Press 'q' to quit, 's' to save", (10, 140),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # 화면에 표시
        cv2.imshow('PaddleOCR - Real-time Korean Text Recognition', display_frame)
        
        # 키 입력 처리
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 'q' 또는 ESC
            print("\n종료 요청됨")
            break
        elif key == ord('s'):  # 's' 키로 스크린샷 저장
            filename = f"ocr_capture_{int(time.time())}.jpg"
            cv2.imwrite(filename, display_frame)
            print(f"\n✓ 스크린샷 저장: {filename}")
            
            # 텍스트도 파일로 저장
            if ocr_text_list:
                txt_filename = f"ocr_text_{int(time.time())}.txt"
                with open(txt_filename, 'w', encoding='utf-8') as f:
                    for idx, (text, score) in enumerate(ocr_text_list, 1):
                        f.write(f"{idx}. [{score:.2f}] {text}\n")
                print(f"✓ 텍스트 저장: {txt_filename}")

except KeyboardInterrupt:
    print("\n\n사용자에 의해 중단되었습니다.")
except Exception as e:
    print(f"\n오류 발생: {e}")
    import traceback
    traceback.print_exc()
finally:
    # 리소스 해제
    print("\n리소스 정리 중...")
    cap.release()
    cv2.destroyAllWindows()
    print("프로그램 정상 종료")

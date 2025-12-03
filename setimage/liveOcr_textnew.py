import os
# Qt 플러그인 문제 해결
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont
import time

# ===== 설정 =====
CAMERA_ID = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
OCR_INTERVAL = 5  # 5 프레임마다 OCR 실행
CONFIDENCE_THRESHOLD = 0.2  # 신뢰도 임계값을 0.5에서 0.2로 낮춤
FONT_PATH = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"

# ===== PaddleOCR 초기화 (최적화된 파라미터) =====
print("PaddleOCR 초기화 중...")
print("한국어 모델 로딩 및 최적화 설정 적용...")
ocr = PaddleOCR(
    lang='korean',
    device='cpu'
)
print("✓ 초기화 완료!")

# ===== 웹캠 열기 =====
print(f"\n웹캠 {CAMERA_ID} 열기 시도...")
cap = cv2.VideoCapture(CAMERA_ID)

if not cap.isOpened():
    print(f"오류: 웹캠 {CAMERA_ID}를 열 수 없습니다.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"✓ 웹캠 열림 성공! 해상도: {actual_width}x{actual_height}")

print("\n" + "=" * 70)
print("📌 OCR 설정:")
print(f"  - 신뢰도 임계값: {CONFIDENCE_THRESHOLD} (낮춰서 더 많이 검출)")
print(f"  - OCR 실행 간격: {OCR_INTERVAL} 프레임마다")
print(f"  - 언어: 한국어")
print("\n💡 팁:")
print("  - 텍스트를 카메라 가까이에 가져가세요")
print("  - 조명이 밝은 곳에서 촬영하세요")
print("  - 텍스트가 흐릿하지 않고 선명해야 합니다")
print("\n조작 방법:")
print("  - 'q' 또는 ESC: 프로그램 종료")
print("  - 's': 현재 화면 + OCR 원본 결과 저장")
print("  - 'd': 디버그 모드 ON/OFF (원본 OCR 결과 출력)")
print("=" * 70 + "\n")

# ===== 변수 초기화 =====
frame_count = 0
last_ocr_result = None
prev_time = time.time()
ocr_text_list = []
debug_mode = False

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
                
                # 디버그: 원본 결과 구조 출력
                if debug_mode:
                    print("\n" + "="*50)
                    print("🔍 [DEBUG] OCR 원본 결과:")
                    print(f"결과 타입: {type(result)}")
                    print(f"결과 길이: {len(result) if result else 0}")
                    if result:
                        for idx, res in enumerate(result):
                            print(f"\n  [페이지/영역 {idx}]")
                            print(f"  타입: {type(res)}")
                            if isinstance(res, list) and len(res) > 0:
                                print(f"  항목 수: {len(res)}")
                                for i, item in enumerate(res[:3]):  # 처음 3개만 출력
                                    print(f"    항목 {i}: {item}")
                                if len(res) > 3:
                                    print(f"    ... (총 {len(res)}개 항목)")
                    print("="*50)
                
                # 결과 확인 및 텍스트 추출
                if result and isinstance(result, list):
                    last_ocr_result = result
                    ocr_text_list = []
                    
                    text_count = 0
                    for res in result:
                        if isinstance(res, list):
                            for item in res:
                                if isinstance(item, (list, tuple)) and len(item) >= 2:
                                    bbox_coords = item[0]
                                    text_info = item[1]
                                    
                                    # 텍스트와 신뢰도 추출
                                    if isinstance(text_info, (list, tuple)):
                                        text = text_info[0] if len(text_info) > 0 else ""
                                        score = text_info[1] if len(text_info) > 1 else 0.0
                                    else:
                                        text = str(text_info)
                                        score = 1.0
                                    
                                    # 신뢰도 필터링 (매우 낮게 설정)
                                    if text and score > CONFIDENCE_THRESHOLD:
                                        ocr_text_list.append((text, score))
                                        text_count += 1
                    
                    if text_count > 0:
                        print(f"✅ {text_count}개 텍스트 인식!")
                        print("📝 인식된 텍스트:")
                        for idx, (text, score) in enumerate(ocr_text_list, 1):
                            print(f"  {idx}. [{score:.3f}] {text}")
                    else:
                        print("❌ 텍스트 없음 (신뢰도 임계값 이상 없음)")
                        print(f"   💡 'd' 키를 눌러 디버그 모드로 원본 결과 확인하세요")
                else:
                    print("❌ 결과 없음 또는 잘못된 형식")
                    
            except Exception as e:
                print(f"❌ 오류: {e}")
                import traceback
                traceback.print_exc()
                last_ocr_result = None
        
        # 마지막 OCR 결과 시각화
        if last_ocr_result:
            frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            image_pil = Image.fromarray(frame_rgb)
            draw = ImageDraw.Draw(image_pil)
            
            base_font_size = max(int(frame.shape[0] * 0.03), 24)
            try:
                font = ImageFont.truetype(FONT_PATH, base_font_size)
            except:
                font = ImageFont.load_default()
            
            # 결과 순회
            for res in last_ocr_result:
                if isinstance(res, list):
                    for item in res:
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            bbox_coords = item[0]
                            text_info = item[1]
                            
                            if isinstance(text_info, (list, tuple)):
                                text = text_info[0] if len(text_info) > 0 else ""
                                score = text_info[1] if len(text_info) > 1 else 1.0
                            else:
                                text = str(text_info)
                                score = 1.0
                            
                            if score > CONFIDENCE_THRESHOLD:
                                bbox = np.array(bbox_coords, dtype=np.int32)
                                
                                # Bounding Box 그리기
                                draw.polygon([tuple(point) for point in bbox], 
                                           outline="red", width=3)
                                
                                # 텍스트 배경
                                x, y = bbox[0]
                                text_display = f"{text}"
                                
                                try:
                                    bbox_text = draw.textbbox((x, y - base_font_size - 10), 
                                                             text_display, font=font)
                                    # 배경 그리기
                                    padding = 5
                                    bg_bbox = (bbox_text[0]-padding, bbox_text[1]-padding, 
                                             bbox_text[2]+padding, bbox_text[3]+padding)
                                    draw.rectangle(bg_bbox, fill=(0, 0, 0))
                                except:
                                    pass
                                
                                # 텍스트 출력 (노란색)
                                draw.text((x, y - base_font_size - 10), 
                                        text_display, 
                                        font=font, fill=(255, 255, 0))
            
            display_frame = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        
        # FPS 및 정보 표시
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        cv2.putText(display_frame, f"Detected: {len(ocr_text_list)}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        cv2.putText(display_frame, f"Threshold: {CONFIDENCE_THRESHOLD}", (10, 140),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        debug_text = "DEBUG: ON" if debug_mode else "DEBUG: OFF (press 'd')"
        cv2.putText(display_frame, debug_text, (10, 190),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 100), 2)
        
        # 화면에 표시
        cv2.imshow('PaddleOCR - Korean Text Recognition', display_frame)
        
        # 키 입력 처리
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n\n종료 요청됨")
            break
        elif key == ord('s'):
            # 스크린샷 및 디버그 정보 저장
            timestamp = int(time.time())
            img_filename = f"ocr_capture_{timestamp}.jpg"
            cv2.imwrite(img_filename, display_frame)
            print(f"\n✅ 스크린샷 저장: {img_filename}")
            
            # 원본 프레임도 저장
            raw_filename = f"ocr_raw_{timestamp}.jpg"
            cv2.imwrite(raw_filename, frame)
            print(f"✅ 원본 프레임 저장: {raw_filename}")
            
            # 텍스트 저장
            if ocr_text_list:
                txt_filename = f"ocr_text_{timestamp}.txt"
                with open(txt_filename, 'w', encoding='utf-8') as f:
                    f.write(f"OCR 결과 (신뢰도 임계값: {CONFIDENCE_THRESHOLD})\n")
                    f.write("="*50 + "\n\n")
                    for idx, (text, score) in enumerate(ocr_text_list, 1):
                        f.write(f"{idx}. [{score:.3f}] {text}\n")
                print(f"✅ 텍스트 저장: {txt_filename}")
            else:
                print("⚠️ 인식된 텍스트가 없어 텍스트 파일은 저장하지 않았습니다.")
        
        elif key == ord('d'):
            # 디버그 모드 토글
            debug_mode = not debug_mode
            print(f"\n🔍 디버그 모드: {'ON' if debug_mode else 'OFF'}")

except KeyboardInterrupt:
    print("\n\n사용자에 의해 중단되었습니다.")
except Exception as e:
    print(f"\n오류 발생: {e}")
    import traceback
    traceback.print_exc()
finally:
    print("\n리소스 정리 중...")
    cap.release()
    cv2.destroyAllWindows()
    print("프로그램 정상 종료")

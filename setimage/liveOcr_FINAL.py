import os
# Qt 플러그인 문제 해결
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont
import time
import json

# ===== 설정 =====
CAMERA_ID = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
OCR_INTERVAL = 5  # 5 프레임마다 OCR 실행
CONFIDENCE_THRESHOLD = 0.3  # 신뢰도 임계값
FONT_PATH = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"

# ===== PaddleOCR 초기화 (공식 예제 형식) =====
print("PaddleOCR 초기화 중...")
ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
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
print(f"  - 신뢰도 임계값: {CONFIDENCE_THRESHOLD}")
print(f"  - OCR 실행 간격: {OCR_INTERVAL} 프레임마다")
print(f"  - 언어: 한국어")
print("\n💡 팁:")
print("  - 텍스트를 카메라 가까이에 가져가세요")
print("  - 조명이 밝고 텍스트가 선명해야 잘 인식됩니다")
print("\n조작 방법:")
print("  - 'q' 또는 ESC: 프로그램 종료")
print("  - 's': 현재 화면 + OCR 결과 저장 (이미지/JSON)")
print("  - 'd': 디버그 모드 ON/OFF")
print("=" * 70 + "\n")

# ===== 변수 초기화 =====
frame_count = 0
last_result = None
prev_time = time.time()
ocr_text_list = []
debug_mode = False

def extract_texts_from_result(result):
    """OCR 결과에서 텍스트 추출 (공식 API 형식)"""
    texts = []
    
    for res in result:
        # 공식 API: res.json 속성으로 JSON 접근
        if hasattr(res, 'json'):
            result_json = res.json
        else:
            result_json = res
        
        # JSON에서 텍스트 추출
        if isinstance(result_json, dict):
            # rec_texts 키로 직접 접근
            if 'rec_texts' in result_json:
                texts.extend(result_json['rec_texts'])
            # dt_polys와 rec_texts가 있는 경우
            elif 'dt_polys' in result_json and 'rec_texts' in result_json:
                for text, score in zip(result_json['rec_texts'], result_json.get('rec_scores', [1.0]*len(result_json['rec_texts']))):
                    if score >= CONFIDENCE_THRESHOLD:
                        texts.append({'text': text, 'score': score})
        
        # 리스트 형식 (구버전 호환)
        elif isinstance(res, list):
            for item in res:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    text_info = item[1]
                    if isinstance(text_info, (list, tuple)):
                        text = text_info[0] if len(text_info) > 0 else ""
                        score = text_info[1] if len(text_info) > 1 else 1.0
                    else:
                        text = str(text_info)
                        score = 1.0
                    
                    if text and score >= CONFIDENCE_THRESHOLD:
                        texts.append({'text': text, 'score': score})
    
    return texts

def draw_ocr_on_frame(frame, result):
    """프레임에 OCR 결과 그리기"""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(image_pil)
    
    base_font_size = max(int(frame.shape[0] * 0.03), 24)
    try:
        font = ImageFont.truetype(FONT_PATH, base_font_size)
    except:
        font = ImageFont.load_default()
    
    for res in result:
        # JSON 형식으로 접근
        if hasattr(res, 'json'):
            result_json = res.json
        else:
            result_json = res
        
        # 바운딩 박스와 텍스트 추출
        boxes = []
        texts = []
        scores = []
        
        if isinstance(result_json, dict):
            if 'dt_polys' in result_json:
                boxes = result_json['dt_polys']
                texts = result_json.get('rec_texts', [])
                scores = result_json.get('rec_scores', [1.0] * len(texts))
        elif isinstance(res, list):
            for item in res:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    boxes.append(item[0])
                    text_info = item[1]
                    if isinstance(text_info, (list, tuple)):
                        texts.append(text_info[0] if len(text_info) > 0 else "")
                        scores.append(text_info[1] if len(text_info) > 1 else 1.0)
                    else:
                        texts.append(str(text_info))
                        scores.append(1.0)
        
        # 그리기
        for box, text, score in zip(boxes, texts, scores):
            if score >= CONFIDENCE_THRESHOLD:
                bbox = np.array(box, dtype=np.int32)
                
                # Bounding Box 그리기 (빨간색)
                draw.polygon([tuple(point) for point in bbox], outline="red", width=3)
                
                # 텍스트 배경
                x, y = bbox[0]
                text_display = f"{text}"
                
                try:
                    bbox_text = draw.textbbox((x, y - base_font_size - 10), 
                                             text_display, font=font)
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
    
    return cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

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
            
            # 임시 파일로 저장 (PaddleOCR는 파일 경로 또는 numpy 배열 필요)
            temp_img_path = "/tmp/ocr_temp_frame.jpg"
            cv2.imwrite(temp_img_path, frame)
            
            try:
                # OCR 수행 (공식 API 형식)
                result = ocr.predict(input=temp_img_path)
                
                # 디버그: 결과 출력
                if debug_mode:
                    print("\n" + "="*60)
                    print("🔍 [DEBUG] OCR 결과:")
                    for res in result:
                        res.print()
                    print("="*60)
                
                # 텍스트 추출
                ocr_text_list = extract_texts_from_result(result)
                last_result = result
                
                if len(ocr_text_list) > 0:
                    print(f"✅ {len(ocr_text_list)}개 텍스트 인식!")
                    print("📝 인식된 텍스트:")
                    for idx, item in enumerate(ocr_text_list, 1):
                        if isinstance(item, dict):
                            print(f"  {idx}. [{item['score']:.3f}] {item['text']}")
                        else:
                            print(f"  {idx}. {item}")
                else:
                    print("❌ 텍스트 없음")
                    if not debug_mode:
                        print("   💡 'd' 키를 눌러 디버그 모드로 원본 결과 확인")
                
            except Exception as e:
                print(f"❌ OCR 오류: {e}")
                if debug_mode:
                    import traceback
                    traceback.print_exc()
                last_result = None
        
        # OCR 결과 시각화
        if last_result:
            display_frame = draw_ocr_on_frame(display_frame, last_result)
        
        # FPS 및 정보 표시
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        cv2.putText(display_frame, f"Texts: {len(ocr_text_list)}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        debug_text = "DEBUG: ON" if debug_mode else "DEBUG: OFF (press 'd')"
        cv2.putText(display_frame, debug_text, (10, 140),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 100), 2)
        
        # 화면에 표시
        cv2.imshow('PaddleOCR 3.0 - Real-time Korean OCR', display_frame)
        
        # 키 입력 처리
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n\n종료 요청됨")
            break
        elif key == ord('s'):
            # 공식 API 형식으로 저장
            timestamp = int(time.time())
            save_dir = f"output_{timestamp}"
            os.makedirs(save_dir, exist_ok=True)
            
            if last_result:
                print(f"\n✅ 결과 저장 중...")
                for res in last_result:
                    # 공식 API 메서드 사용
                    res.save_to_img(save_dir)
                    res.save_to_json(save_dir)
                print(f"✅ 저장 완료: {save_dir}/ 디렉토리")
            
            # 화면 캡처도 저장
            screen_path = os.path.join(save_dir, "screen_capture.jpg")
            cv2.imwrite(screen_path, display_frame)
            print(f"✅ 화면 캡처: {screen_path}")
            
        elif key == ord('d'):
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
    
    # 임시 파일 정리
    temp_path = "/tmp/ocr_temp_frame.jpg"
    if os.path.exists(temp_path):
        os.remove(temp_path)
    
    print("프로그램 정상 종료")

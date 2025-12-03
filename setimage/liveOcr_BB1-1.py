import os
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
OCR_INTERVAL = 5
CONFIDENCE_THRESHOLD = 0.3
FONT_PATH = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"

# 약품 상호 감지 설정
DETECT_BRAND_NAME = True  # 가장 큰 글씨 감지 활성화
CENTER_WEIGHT = 0.3  # 중앙 위치 가중치 (0.0~1.0)

# ===== PaddleOCR 초기화 =====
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
print(f"  - 약품 상호 자동 감지: {'활성화 ✓' if DETECT_BRAND_NAME else '비활성화'}")
print(f"  - 중앙 위치 가중치: {CENTER_WEIGHT}")
print("\n💊 약품 상호 감지:")
print("  - 가장 큰 바운딩 박스를 약품 상호로 인식합니다")
print("  - 약품 상호는 파란색 박스로 강조 표시됩니다")
print("\n조작 방법:")
print("  - 'q': 프로그램 종료")
print("  - 's': 현재 화면 + OCR 결과 저장")
print("  - 'd': 디버그 모드 ON/OFF")
print("  - 'b': 약품 상호 감지 ON/OFF")
print("=" * 70 + "\n")

# ===== 변수 초기화 =====
frame_count = 0
last_result = None
prev_time = time.time()
ocr_text_list = []
brand_name_info = None  # 약품 상호 정보
debug_mode = False

def calculate_bbox_area(bbox):
    """바운딩 박스의 면적 계산"""
    bbox = np.array(bbox)
    width = np.max(bbox[:, 0]) - np.min(bbox[:, 0])
    height = np.max(bbox[:, 1]) - np.min(bbox[:, 1])
    return width * height

def get_bbox_center(bbox):
    """바운딩 박스의 중심점 계산"""
    bbox = np.array(bbox)
    center_x = np.mean(bbox[:, 0])
    center_y = np.mean(bbox[:, 1])
    return center_x, center_y

def calculate_center_distance(bbox, image_center):
    """바운딩 박스 중심과 이미지 중심 사이의 거리 계산 (정규화)"""
    bbox_center = get_bbox_center(bbox)
    distance = np.sqrt(
        (bbox_center[0] - image_center[0])**2 + 
        (bbox_center[1] - image_center[1])**2
    )
    # 이미지 대각선 길이로 정규화
    diagonal = np.sqrt(image_center[0]**2 + image_center[1]**2)
    return distance / diagonal if diagonal > 0 else 1.0

def find_brand_name(result, image_shape):
    """가장 큰 글씨(약품 상호) 찾기"""
    if not result:
        return None
    
    image_center = (image_shape[1] / 2, image_shape[0] / 2)
    max_score = -1
    brand_info = None
    
    for res in result:
        if isinstance(res, list):
            for item in res:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    bbox_coords = item[0]
                    text_info = item[1]
                    
                    if isinstance(text_info, (list, tuple)):
                        text = text_info[0] if len(text_info) > 0 else ""
                        confidence = text_info[1] if len(text_info) > 1 else 1.0
                    else:
                        text = str(text_info)
                        confidence = 1.0
                    
                    if not text or confidence < CONFIDENCE_THRESHOLD:
                        continue
                    
                    # 면적 계산
                    area = calculate_bbox_area(bbox_coords)
                    
                    # 중앙 거리 계산 (0~1, 가까울수록 작음)
                    center_dist = calculate_center_distance(bbox_coords, image_center)
                    
                    # 종합 점수 계산: 면적이 클수록 높고, 중앙에 가까울수록 높음
                    # area는 이미 픽셀 단위, center_dist는 0~1
                    score = area * (1.0 - CENTER_WEIGHT * center_dist)
                    
                    if score > max_score:
                        max_score = score
                        brand_info = {
                            'text': text,
                            'confidence': confidence,
                            'bbox': bbox_coords,
                            'area': area,
                            'center_distance': center_dist,
                            'score': score
                        }
    
    return brand_info

def draw_ocr_on_frame(frame, result, brand_name_info=None):
    """프레임에 OCR 결과 그리기 (약품 상호 강조)"""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(image_pil)
    
    base_font_size = max(int(frame.shape[0] * 0.03), 24)
    brand_font_size = max(int(frame.shape[0] * 0.05), 36)  # 약품 상호용 큰 폰트
    
    try:
        font = ImageFont.truetype(FONT_PATH, base_font_size)
        brand_font = ImageFont.truetype(FONT_PATH, brand_font_size)
    except:
        font = ImageFont.load_default()
        brand_font = ImageFont.load_default()
    
    # 약품 상호 bbox (나중에 그릴 것)
    brand_bbox_coords = None
    if brand_name_info:
        brand_bbox_coords = brand_name_info['bbox']
    
    for res in result:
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
                    
                    if score < CONFIDENCE_THRESHOLD:
                        continue
                    
                    bbox = np.array(bbox_coords, dtype=np.int32)
                    
                    # 약품 상호인지 확인
                    is_brand = (brand_bbox_coords is not None and 
                               np.array_equal(bbox_coords, brand_bbox_coords))
                    
                    if is_brand:
                        # 약품 상호: 두꺼운 파란색 박스
                        draw.polygon([tuple(point) for point in bbox], 
                                   outline="blue", width=5)
                        
                        # 텍스트 배경 (파란색)
                        x, y = bbox[0]
                        text_display = f"💊 {text}"
                        
                        try:
                            bbox_text = draw.textbbox((x, y - brand_font_size - 15), 
                                                     text_display, font=brand_font)
                            padding = 8
                            bg_bbox = (bbox_text[0]-padding, bbox_text[1]-padding, 
                                     bbox_text[2]+padding, bbox_text[3]+padding)
                            draw.rectangle(bg_bbox, fill=(0, 0, 128))  # 진한 파란색 배경
                        except:
                            pass
                        
                        # 텍스트 출력 (흰색)
                        draw.text((x, y - brand_font_size - 15), 
                                text_display, 
                                font=brand_font, fill=(255, 255, 255))
                    else:
                        # 일반 텍스트: 빨간색 박스
                        draw.polygon([tuple(point) for point in bbox], 
                                   outline="red", width=2)
                        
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
        
        # OCR 실행
        if frame_count % OCR_INTERVAL == 0:
            print(f"\n[프레임 {frame_count}] OCR 실행 중...", end=" ")
            
            temp_img_path = "/tmp/ocr_temp_frame.jpg"
            cv2.imwrite(temp_img_path, frame)
            
            try:
                result = ocr.predict(input=temp_img_path)
                
                if debug_mode:
                    print("\n" + "="*60)
                    print("🔍 [DEBUG] OCR 결과:")
                    for res in result:
                        if hasattr(res, 'print'):
                            res.print()
                    print("="*60)
                
                # 텍스트 추출
                ocr_text_list = []
                for res in result:
                    if isinstance(res, list):
                        for item in res:
                            if isinstance(item, (list, tuple)) and len(item) >= 2:
                                text_info = item[1]
                                if isinstance(text_info, (list, tuple)):
                                    text = text_info[0] if len(text_info) > 0 else ""
                                    score = text_info[1] if len(text_info) > 1 else 1.0
                                    if text and score >= CONFIDENCE_THRESHOLD:
                                        ocr_text_list.append({'text': text, 'score': score})
                
                last_result = result
                
                # 약품 상호 찾기
                if DETECT_BRAND_NAME:
                    brand_name_info = find_brand_name(result, frame.shape)
                    
                    if brand_name_info:
                        print(f"\n✅ {len(ocr_text_list)}개 텍스트 인식!")
                        print(f"\n💊 [약품 상호 감지]")
                        print(f"  📌 상호명: {brand_name_info['text']}")
                        print(f"  📊 신뢰도: {brand_name_info['confidence']:.3f}")
                        print(f"  📏 면적: {brand_name_info['area']:.0f} 픽셀²")
                        print(f"  🎯 중앙 거리: {brand_name_info['center_distance']:.3f}")
                        print(f"  ⭐ 종합 점수: {brand_name_info['score']:.0f}")
                        
                        print(f"\n📝 기타 인식된 텍스트:")
                        for idx, item in enumerate(ocr_text_list, 1):
                            if item['text'] != brand_name_info['text']:
                                print(f"  {idx}. [{item['score']:.3f}] {item['text']}")
                    else:
                        print(f"✅ {len(ocr_text_list)}개 텍스트 인식 (약품 상호 미감지)")
                else:
                    if len(ocr_text_list) > 0:
                        print(f"✅ {len(ocr_text_list)}개 텍스트 인식!")
                        for idx, item in enumerate(ocr_text_list, 1):
                            print(f"  {idx}. [{item['score']:.3f}] {item['text']}")
                    else:
                        print("❌ 텍스트 없음")
                
            except Exception as e:
                print(f"❌ OCR 오류: {e}")
                if debug_mode:
                    import traceback
                    traceback.print_exc()
                last_result = None
        
        # OCR 결과 시각화
        if last_result:
            display_frame = draw_ocr_on_frame(display_frame, last_result, brand_name_info)
        
        # FPS 및 정보 표시
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        cv2.putText(display_frame, f"Texts: {len(ocr_text_list)}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        # 약품 상호 표시
        if brand_name_info and DETECT_BRAND_NAME:
            brand_text = f"Brand: {brand_name_info['text'][:15]}..."
            cv2.putText(display_frame, brand_text, (10, 140),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 100, 255), 2)
        
        status_text = f"Brand Detect: {'ON' if DETECT_BRAND_NAME else 'OFF'} (press 'b')"
        cv2.putText(display_frame, status_text, (10, 190),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 255), 2)
        
        # 화면 표시
        cv2.imshow('PaddleOCR - Medication Brand Name Detection', display_frame)
        
        # 키 입력 처리
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n\n종료 요청됨")
            break
        elif key == ord('s'):
            timestamp = int(time.time())
            save_dir = f"output_{timestamp}"
            os.makedirs(save_dir, exist_ok=True)
            
            # 화면 캡처 저장
            screen_path = os.path.join(save_dir, "screen_capture.jpg")
            cv2.imwrite(screen_path, display_frame)
            print(f"\n✅ 화면 캡처: {screen_path}")
            
            # 약품 상호 정보 저장
            if brand_name_info:
                info_path = os.path.join(save_dir, "brand_info.json")
                with open(info_path, 'w', encoding='utf-8') as f:
                    json.dump({
                        'brand_name': brand_name_info['text'],
                        'confidence': brand_name_info['confidence'],
                        'area': brand_name_info['area'],
                        'center_distance': brand_name_info['center_distance'],
                        'score': brand_name_info['score']
                    }, f, ensure_ascii=False, indent=2)
                print(f"✅ 약품 상호 정보: {info_path}")
            
            # OCR 전체 결과 저장
            if last_result:
                for res in last_result:
                    if hasattr(res, 'save_to_img'):
                        res.save_to_img(save_dir)
                    if hasattr(res, 'save_to_json'):
                        res.save_to_json(save_dir)
                print(f"✅ OCR 결과 저장: {save_dir}/")
        
        elif key == ord('d'):
            debug_mode = not debug_mode
            print(f"\n🔍 디버그 모드: {'ON' if debug_mode else 'OFF'}")
        
        elif key == ord('b'):
            DETECT_BRAND_NAME = not DETECT_BRAND_NAME
            print(f"\n💊 약품 상호 감지: {'ON' if DETECT_BRAND_NAME else 'OFF'}")
            if not DETECT_BRAND_NAME:
                brand_name_info = None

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
    
    if os.path.exists("/tmp/ocr_temp_frame.jpg"):
        os.remove("/tmp/ocr_temp_frame.jpg")
    
    print("프로그램 정상 종료")

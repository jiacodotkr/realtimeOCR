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
FRAME_WIDTH = 720
FRAME_HEIGHT = 720
OCR_INTERVAL = 5
CONFIDENCE_THRESHOLD = 0.3
FONT_PATH = "/home/intel/Documents/medibuddy/OCR/복약지도서test.png"

DETECT_BRAND_NAME = True
CENTER_WEIGHT = 0.3

# ===== PaddleOCR 초기화 =====
print("PaddleOCR 초기화...")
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
print("OCR 설정:")
print(f"  - 신뢰도 임계값: {CONFIDENCE_THRESHOLD}")
print(f"  - 약품 상호 자동 감지: 활성화")
print("\n조작 방법:")
print("  - 'q': 종료  |  's': 저장  |  'd': 디버그  |  'b': 약품명 ON/OFF")
print("=" * 70 + "\n")

# ===== 변수 초기화 =====
frame_count = 0
last_result = None
prev_time = time.time()
ocr_text_list = []
brand_name_info = None
debug_mode = False

def extract_ocr_data_from_result(result):
    """
    OCRResult 객체에서 데이터 추출 (수정된 버전)
    """
    ocr_data = []
    
    for res in result:
        dt_polys = None
        rec_texts = None
        rec_scores = None
        
        # 방법 1: OCRResult는 딕셔너리처럼 동작 - 직접 접근
        try:
            dt_polys = res['dt_polys']
            rec_texts = res['rec_texts']
            rec_scores = res['rec_scores']
            
            if debug_mode:
                print(f"   ✓ 딕셔너리 직접 접근 성공!")
                print(f"     - dt_polys: {len(dt_polys)}개")
                print(f"     - rec_texts: {rec_texts[:3] if len(rec_texts) > 3 else rec_texts}")
                print(f"     - rec_scores: {rec_scores[:3] if len(rec_scores) > 3 else rec_scores}")
        except:
            if debug_mode:
                print(f"   ✗ 딕셔너리 직접 접근 실패")
        
        # 방법 2: res.get() 메서드 사용
        if dt_polys is None:
            try:
                dt_polys = res.get('dt_polys')
                rec_texts = res.get('rec_texts')
                rec_scores = res.get('rec_scores')
                
                if debug_mode and dt_polys is not None:
                    print(f"   ✓ res.get() 메서드 성공!")
            except:
                if debug_mode:
                    print(f"   ✗ res.get() 메서드 실패")
        
        # 데이터가 추출되었으면 처리
        if dt_polys is not None and rec_texts is not None and rec_scores is not None:
            # numpy 배열을 리스트로 변환
            if hasattr(dt_polys, 'tolist'):
                dt_polys = dt_polys.tolist()
            if hasattr(rec_scores, 'tolist'):
                rec_scores = rec_scores.tolist()
            
            # 데이터 결합
            for bbox, text, score in zip(dt_polys, rec_texts, rec_scores):
                if score >= CONFIDENCE_THRESHOLD:
                    ocr_data.append({
                        'bbox': bbox,
                        'text': text,
                        'score': float(score)
                    })
            
            if debug_mode:
                print(f"   ✓ 최종 추출: {len(ocr_data)}개 (임계값 {CONFIDENCE_THRESHOLD} 이상)")
    
    return ocr_data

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
    """바운딩 박스 중심과 이미지 중심 사이의 거리 계산"""
    bbox_center = get_bbox_center(bbox)
    distance = np.sqrt(
        (bbox_center[0] - image_center[0])**2 + 
        (bbox_center[1] - image_center[1])**2
    )
    diagonal = np.sqrt(image_center[0]**2 + image_center[1]**2)
    return distance / diagonal if diagonal > 0 else 1.0

def find_brand_name(ocr_data, image_shape):
    """가장 큰 글씨 찾기"""
    if not ocr_data:
        return None
    
    image_center = (image_shape[1] / 2, image_shape[0] / 2)
    max_score = -1
    brand_info = None
    
    for item in ocr_data:
        bbox = item['bbox']
        text = item['text']
        confidence = item['score']
        
        area = calculate_bbox_area(bbox)
        center_dist = calculate_center_distance(bbox, image_center)
        score = area * (1.0 - CENTER_WEIGHT * center_dist)
        
        if score > max_score:
            max_score = score
            brand_info = {
                'text': text,
                'confidence': confidence,
                'bbox': bbox,
                'area': area,
                'center_distance': center_dist,
                'score': score
            }
    
    return brand_info

def draw_ocr_on_frame(frame, ocr_data, brand_name_info=None):
    """프레임에 OCR 결과 그리기"""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(image_pil)
    
    base_font_size = max(int(frame.shape[0] * 0.03), 24)
    brand_font_size = max(int(frame.shape[0] * 0.05), 36)
    
    try:
        font = ImageFont.truetype(FONT_PATH, base_font_size)
        brand_font = ImageFont.truetype(FONT_PATH, brand_font_size)
    except:
        font = ImageFont.load_default()
        brand_font = ImageFont.load_default()
    
    brand_bbox_coords = None
    if brand_name_info:
        brand_bbox_coords = brand_name_info['bbox']
    
    for item in ocr_data:
        bbox_coords = item['bbox']
        text = item['text']
        score = item['score']
        
        bbox = np.array(bbox_coords, dtype=np.int32)
        
        is_brand = (brand_bbox_coords is not None and 
                   np.array_equal(bbox_coords, brand_bbox_coords))
        
        if is_brand:
            draw.polygon([tuple(point) for point in bbox], 
                       outline="blue", width=5)
            
            x, y = bbox[0]
            text_display = f"{text}"
            
            try:
                bbox_text = draw.textbbox((x, y - brand_font_size - 15), 
                                         text_display, font=brand_font)
                padding = 8
                bg_bbox = (bbox_text[0]-padding, bbox_text[1]-padding, 
                         bbox_text[2]+padding, bbox_text[3]+padding)
                draw.rectangle(bg_bbox, fill=(0, 0, 128))
            except:
                pass
            
            draw.text((x, y - brand_font_size - 15), 
                    text_display, 
                    font=brand_font, fill=(255, 255, 255))
        else:
            draw.polygon([tuple(point) for point in bbox], 
                       outline="red", width=2)
            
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
                
                # 데이터 추출
                ocr_data = extract_ocr_data_from_result(result)
                
                ocr_text_list = [{'text': item['text'], 'score': item['score']} 
                                for item in ocr_data]
                last_result = result
                
                # 약품 상호 찾기
                if DETECT_BRAND_NAME and ocr_data:
                    brand_name_info = find_brand_name(ocr_data, frame.shape)
                    
                    if brand_name_info:
                        print(f"\n✅ {len(ocr_text_list)}개 텍스트 인식!")
                        print(f"\n [약정보 감지]")
                        print(f"  약품명: {brand_name_info['text']}")
                        print(f"  신뢰도: {brand_name_info['confidence']:.3f}")
                        print(f"  면적: {brand_name_info['area']:.0f} 픽셀²")
                        print(f"  중앙 거리: {brand_name_info['center_distance']:.3f}")
                        
                        print(f"\n 기타 인식된 텍스트:")
                        for idx, item in enumerate(ocr_text_list, 1):
                            if item['text'] != brand_name_info['text']:
                                print(f"  {idx}. [{item['score']:.3f}] {item['text']}")
                    else:
                        print(f"✅ {len(ocr_text_list)}개 텍스트 인식")
                else:
                    if len(ocr_text_list) > 0:
                        print(f"✅ {len(ocr_text_list)}개 텍스트 인식!")
                        for idx, item in enumerate(ocr_text_list, 1):
                            print(f"  {idx}. [{item['score']:.3f}] {item['text']}")
                    else:
                        print("❌ 텍스트 없음")
                
                last_ocr_data = ocr_data
                
            except Exception as e:
                print(f"❌ OCR 오류: {e}")
                if debug_mode:
                    import traceback
                    traceback.print_exc()
                last_result = None
                last_ocr_data = []
        
        # OCR 결과 시각화
        if 'last_ocr_data' in locals() and last_ocr_data:
            display_frame = draw_ocr_on_frame(display_frame, last_ocr_data, brand_name_info)
        
        # FPS 및 정보 표시
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        cv2.putText(display_frame, f"Texts: {len(ocr_text_list)}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        if brand_name_info and DETECT_BRAND_NAME:
            brand_text = f"Brand: {brand_name_info['text'][:15]}..."
            cv2.putText(display_frame, brand_text, (10, 140),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 100, 255), 2)
        
        debug_text = f"DEBUG: {'ON' if debug_mode else 'OFF'} (press 'd')"
        cv2.putText(display_frame, debug_text, (10, 190),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 100), 2)
        
        # 화면 표시
        cv2.imshow('PaddleOCR - Medication Brand Detection', display_frame)
        
        # 키 입력
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n\n종료 요청됨")
            break
        elif key == ord('s'):
            timestamp = int(time.time())
            save_dir = f"output_{timestamp}"
            os.makedirs(save_dir, exist_ok=True)
            
            screen_path = os.path.join(save_dir, "screen_capture.jpg")
            cv2.imwrite(screen_path, display_frame)
            print(f"\n✅ 화면 캡처: {screen_path}")
            
            if brand_name_info:
                info_path = os.path.join(save_dir, "brand_info.json")
                with open(info_path, 'w', encoding='utf-8') as f:
                    json.dump({
                        'brand_name': brand_name_info['text'],
                        'confidence': brand_name_info['confidence'],
                        # 'area': brand_name_info['area'],
                        # 'score': brand_name_info['score']
                    }, f, ensure_ascii=False, indent=2)
                print(f"✅ 약품 정보: {info_path}")
            
            if last_result:
                for res in last_result:
                    if hasattr(res, 'save_to_img'):
                        res.save_to_img(save_dir)
                    if hasattr(res, 'save_to_json'):
                        res.save_to_json(save_dir)
                print(f"✅ OCR 결과 저장: {save_dir}/")
        
        elif key == ord('d'):
            debug_mode = not debug_mode
            print(f"\n 디버그 모드: {'ON' if debug_mode else 'OFF'}")
        
        elif key == ord('b'):
            DETECT_BRAND_NAME = not DETECT_BRAND_NAME
            print(f"\n 약품명 감지: {'ON' if DETECT_BRAND_NAME else 'OFF'}")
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

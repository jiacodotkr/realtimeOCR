#지정된 이미지에서 전체 내용 OCR

import os
# 리눅스 환경에서 Qt 플랫폼 플러그인 오류 방지
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont
import json

# ===== 이미지 경로 =====
IMAGE_PATH = "/home/intel/Documents/medibuddy/OCR/denpasa.png"
FONT_PATH = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"

# 분석 설정
CONFIDENCE_THRESHOLD = 0.3
DETECT_BRAND_NAME = True
DEBUG_MODE = True

# ===== [추가됨] JSON 저장을 위한 Numpy 인코더 =====
# Numpy 배열이나 숫자를 JSON이 이해할 수 있는 리스트나 숫자로 변환해줍니다.
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

# ===== 유틸리티 함수들 =====

def extract_ocr_data_from_result(result):
    """OCR 결과에서 데이터 추출"""
    ocr_data = []
    if not result: return ocr_data

    # PaddleOCR 버전/결과에 따라 리스트 구조가 다를 수 있어 순회하며 찾습니다.
    # 보통 result[0]에 데이터가 들어있습니다.
    for res in result:
        dt_polys = res.get('dt_polys') if isinstance(res, dict) else getattr(res, 'dt_polys', None)
        rec_texts = res.get('rec_texts') if isinstance(res, dict) else getattr(res, 'rec_texts', None)
        rec_scores = res.get('rec_scores') if isinstance(res, dict) else getattr(res, 'rec_scores', None)

        if dt_polys is not None and rec_texts is not None:
            if hasattr(dt_polys, 'tolist'): dt_polys = dt_polys.tolist()
            if hasattr(rec_scores, 'tolist'): rec_scores = rec_scores.tolist()
            
            for bbox, text, score in zip(dt_polys, rec_texts, rec_scores):
                if score >= CONFIDENCE_THRESHOLD:
                    ocr_data.append({'bbox': bbox, 'text': text, 'score': float(score)})
    return ocr_data

def find_brand_name(ocr_data, image_shape):
    if not ocr_data: return None
    img_h, img_w = image_shape[:2]
    max_score = -1
    brand_info = None
    
    for item in ocr_data:
        bbox = np.array(item['bbox'])
        text = item['text']
        box_height = np.max(bbox[:, 1]) - np.min(bbox[:, 1])
        
        # 필터링 로직
        if len(text) < 2 and box_height < (img_h * 0.2): continue
        if len(text) > 15: continue
            
        score = box_height * box_height
        if "제품명" in text: score *= 1.2

        if score > max_score:
            max_score = score
            brand_info = item.copy()
            brand_info.update({'ranking_score': score})
    return brand_info

def draw_ocr_on_image(image, ocr_data, brand_info=None):
    # (기존 그리기 로직과 동일하여 생략 없이 그대로 사용)
    img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    h, w = image.shape[:2]
    
    base_font_size = max(int(h * 0.005), 12)
    brand_font_size = max(int(h * 0.03), 20)
    
    try:
        font = ImageFont.truetype(FONT_PATH, base_font_size)
        brand_font = ImageFont.truetype(FONT_PATH, brand_font_size)
    except:
        font = ImageFont.load_default()
        brand_font = ImageFont.load_default()

    brand_bbox = brand_info['bbox'] if brand_info else None

    for item in ocr_data:
        bbox = [tuple(p) for p in item['bbox']]
        text = item['text']
        is_brand = False
        if brand_bbox is not None:
            is_brand = np.array_equal(np.array(item['bbox']), np.array(brand_bbox))
        
        if is_brand:
            color = (0, 0, 255)
            width = 5
            current_font = brand_font
        else:
            color = (0, 0, 0)
            width = 2
            current_font = font
        
        draw.polygon(bbox, outline=color, width=width)
        x, y = item['bbox'][0]
        text_x, text_y = x, y - current_font.size - 2
        
        try:
            left, top, right, bottom = draw.textbbox((text_x, text_y), text, font=current_font)
            draw.rectangle((left-2, top-2, right+2, bottom+2), fill=color)
        except: pass
        draw.text((text_x, text_y), text, font=current_font, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def main():
    print("=" * 50)
    print(f"📷 이미지 OCR 분석 시작: {IMAGE_PATH}")
    print("=" * 50)

    if not os.path.exists(IMAGE_PATH):
        print(f"❌ 오류: 파일 없음 -> {IMAGE_PATH}")
        return
    image = cv2.imread(IMAGE_PATH)

    print("✓ PaddleOCR 엔진 초기화 중...")
    ocr = PaddleOCR(use_doc_orientation_classify=False, lang='korean', device='cpu')

    print("✓ OCR 분석 수행 중...")
    result = ocr.predict(input=image)

    # [요청하신 부분] Raw 데이터 구조 확인
    # print(result) # 필요하면 주석 해제해서 확인하세요

    ocr_data = extract_ocr_data_from_result(result)
    print(f"✓ 텍스트 검출 완료: 총 {len(ocr_data)}개 항목")

# [수정됨] JSON 파일로 저장 (다이어트 버전!)
    # 1. 전체 데이터 저장 (나중에 박스 그릴 때 필요할 수도 있으니 원본은 유지)
    # json.dump(ocr_data, f, ...)  <-- 이건 너무 복잡했죠?

    # 2. "사람 확인용" 심플 데이터 생성
    simple_data = []
    for item in ocr_data:
        simple_data.append({
            'text': item['text'],       # 글자 내용
            'score': item['score']      # 정확도 (0~1)
        })

    json_filename = f"ocr_result_simple_{os.path.basename(IMAGE_PATH)}.json"
    
    try:
        with open(json_filename, 'w', encoding='utf-8') as f:
            # ensure_ascii=False : 한글이 깨지지 않고 그대로 보이게 함
            # indent=4 : 들여쓰기를 해서 보기 좋게 만듦
            json.dump(simple_data, f, ensure_ascii=False, indent=4)
            
        print(f"✓ (사람용) 심플 JSON 저장됨: {json_filename}")
        
        # 보너스: 터미널에도 깔끔하게 5개만 미리보기
        print("\n👀 JSON 내용 미리보기 (상위 5개):")
        print(json.dumps(simple_data[:5], ensure_ascii=False, indent=4))
        
    except Exception as e:
        print(f"❌ JSON 저장 실패: {e}")

    brand_info = None
    if DETECT_BRAND_NAME:
        brand_info = find_brand_name(ocr_data, image.shape)
    
    print("\n" + "-" * 30)
    if brand_info:
        print(f"💊 추정 약품명: {brand_info['text']}")
    else:
        print("💊 추정 약품명: 감지되지 않음")
    print("-" * 30)

    final_image = draw_ocr_on_image(image, ocr_data, brand_info)
    output_filename = f"result_{os.path.basename(IMAGE_PATH)}"
    cv2.imwrite(output_filename, final_image)
    print(f"💾 이미지 저장됨: {output_filename}")

if __name__ == "__main__":
    main()
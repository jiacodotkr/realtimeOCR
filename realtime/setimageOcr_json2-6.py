#문단 박스 그리기 + 내부 OCRs


import os
import cv2
import numpy as np
import json
import warnings
import logging
from paddleocr import PaddleOCR

# ===== 환경 설정 =====
warnings.filterwarnings("ignore")
logging.getLogger("ppocr").setLevel(logging.ERROR)
os.environ["QT_QPA_PLATFORM"] = "xcb"

# 이미지 경로 확인
IMAGE_PATH = "/home/intel/Documents/medibuddy/OCR/test_image/soque.png"

# ==========================================
# 1. 문단 박스 찾기 (튜닝됨 🔥)
# ==========================================
def get_layout_boxes(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    h, w = image.shape[:2]
    
    # [핵심 수정 1] 커널 크기 조정
    # 가로(Width)를 대폭 줄여서 왼쪽/오른쪽 단이 붙지 않게 합니다.
    # 세로(Height)는 적당히 유지해서 줄바꿈은 합칩니다.
    
    k_w = 10  # 가로 팽창을 최소화 (비율 대신 고정값 사용 추천)
    k_h = 30  # 세로는 넉넉하게 주어 문단을 형성
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, k_h))
    
    # 반복 횟수도 줄여서 떡짐 방지
    dilated = cv2.dilate(binary, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    raw_boxes = []
    for cnt in contours:
        x, y, w_rect, h_rect = cv2.boundingRect(cnt)
        # 너무 작은 노이즈 제거
        if w_rect * h_rect < (w * h * 0.002): continue
        raw_boxes.append([x, y, x+w_rect, y+h_rect])
        
    # [핵심 수정 2] "왼쪽 단 -> 오른쪽 단" 정렬 로직
    # 이미지의 가로 중앙선을 기준으로 그룹을 나눕니다.
    center_x = w / 2
    
    left_col = []
    right_col = []
    
    for box in raw_boxes:
        x1, y1, x2, y2 = box
        box_center = (x1 + x2) / 2
        
        if box_center < center_x:
            left_col.append(box)
        else:
            right_col.append(box)
            
    # 각 그룹 내에서는 Y축(위->아래)으로 정렬
    left_col.sort(key=lambda r: r[1])
    right_col.sort(key=lambda r: r[1])
    
    # 최종 순서: 왼쪽 그룹 다 -> 오른쪽 그룹 다
    return left_col + right_col

# ==========================================
# 2. 데이터 추출 (딕셔너리 호환)
# ==========================================
def extract_data_smart(result_item):
    """OCRResult 객체/딕셔너리/리스트 호환 데이터 추출기"""
    extracted_data = []
    try:
        keys = []
        if hasattr(result_item, 'keys'): keys = list(result_item.keys())
        
        # 1. 딕셔너리/객체 방식 접근
        rec_texts = result_item['rec_texts'] if 'rec_texts' in keys else None
        dt_polys = result_item['dt_polys'] if 'dt_polys' in keys else None
        
        if rec_texts is None and 'res' in keys:
             return extract_data_smart(result_item['res'])

        if rec_texts is not None and dt_polys is not None:
            count = len(rec_texts)
            for i in range(count):
                text = rec_texts[i]
                bbox = dt_polys[i]
                if hasattr(bbox, 'tolist'): bbox = bbox.tolist()
                extracted_data.append({'text': text, 'bbox': bbox})
            return extracted_data
            
    except: pass

    # 2. 리스트 방식 접근 (구버전 호환)
    if isinstance(result_item, list):
         try:
             bbox = result_item[0]
             text_obj = result_item[1]
             text = text_obj[0] if isinstance(text_obj, (list, tuple)) else str(text_obj)
             return [{'text': text, 'bbox': bbox}]
         except: pass

    return []

def main():
    print("="*50)
    print(f"🔧 2-Column Layout Fix: {IMAGE_PATH}")
    print("="*50)

    if not os.path.exists(IMAGE_PATH):
        print("❌ 파일 없음")
        return

    image = cv2.imread(IMAGE_PATH)
    if image is None: return

    # 1. 문단 박스 분석 (수정된 로직)
    print("✓ 레이아웃 분석 (좌/우 분리 모드)...")
    layout_boxes = get_layout_boxes(image)
    print(f"  >> 총 {len(layout_boxes)}개의 문단 박스 감지됨 (좌->우 정렬)")

    # 2. OCR 수행
    print("✓ OCR 수행 중...")
    ocr = PaddleOCR(lang='korean', use_angle_cls=True)
    result = ocr.ocr(image)

    # 3. 데이터 추출
    flat_data = []
    if isinstance(result, list):
        for item in result:
            data = extract_data_smart(item)
            if data: flat_data.extend(data)
            else:
                if isinstance(item, list):
                    for sub in item: flat_data.extend(extract_data_smart(sub))

    print(f"  >> 총 {len(flat_data)}개의 텍스트 조각 추출")

    # 4. 매칭 (Mapping)
    final_output = []
    for i, box in enumerate(layout_boxes):
        final_output.append({'id': i+1, 'bbox': box, 'texts': []})
    
    orphan_texts = []

    for item in flat_data:
        text = item['text']
        bbox = item['bbox']
        
        pts = np.array(bbox, dtype=np.float32)
        if pts.size == 8: pts = pts.reshape(4, 2)
        cx = np.mean(pts[:, 0])
        cy = np.mean(pts[:, 1])
        
        matched = False
        for section in final_output:
            sx1, sy1, sx2, sy2 = section['bbox']
            # 약간의 여유(padding)를 두고 포함 여부 판단
            if sx1-10 <= cx <= sx2+10 and sy1-10 <= cy <= sy2+10:
                section['texts'].append({'text': text, 'cx': cx, 'cy': cy})
                matched = True
                break
        
        if not matched:
            orphan_texts.append({'text': text, 'cx': cx, 'cy': cy})

    # 5. 결과 정리 및 시각화
    json_data = []
    vis_img = image.copy()

    print("\n📜 [정렬된 결과 내용]")
    
    for section in final_output:
        sx1, sy1, sx2, sy2 = section['bbox']
        
        texts = section['texts']
        if not texts: continue

        # 시각화 (파란색 박스 + ID)
        cv2.rectangle(vis_img, (sx1, sy1), (sx2, sy2), (255, 0, 0), 2)
        # 박스 순서 표시
        cv2.putText(vis_img, str(section['id']), (sx1, sy1+25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

        # 문단 내부 정렬
        texts.sort(key=lambda x: x['cy'])
        sorted_lines = []
        curr_line = [texts[0]]
        
        for i in range(1, len(texts)):
            if abs(texts[i]['cy'] - curr_line[-1]['cy']) < 15:
                curr_line.append(texts[i])
            else:
                curr_line.sort(key=lambda x: x['cx'])
                sorted_lines.extend(curr_line)
                curr_line = [texts[i]]
        curr_line.sort(key=lambda x: x['cx'])
        sorted_lines.extend(curr_line)
        
        full_content = " ".join([t['text'] for t in sorted_lines])
        
        # 글자수 너무 적으면(노이즈) 스킵 가능
        if len(full_content) < 2: continue

        json_data.append({
            'block_id': section['id'],
            'content': full_content
        })
        print(f"[Block {section['id']}] {full_content[:40]}...")

    # 저장
    json_path = f"final_col_fix_{os.path.basename(IMAGE_PATH)}.json"
    vis_path = f"final_col_vis_{os.path.basename(IMAGE_PATH)}"
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, ensure_ascii=False, indent=4)
    cv2.imwrite(vis_path, vis_img)

    print("\n" + "="*50)
    print(f"💾 JSON 저장됨: {json_path}")
    print(f"📸 박스 확인용 이미지: {vis_path}")
    print("👉 이미지 확인: 이제 박스가 왼쪽/오른쪽 따로 잡히고, 파란 숫자(Block ID)가 왼쪽부터 매겨졌는지 보세요.")

if __name__ == "__main__":
    main()
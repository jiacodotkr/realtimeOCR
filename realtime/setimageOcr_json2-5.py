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

# 파일명 확인!
IMAGE_PATH = "/home/intel/Documents/medibuddy/OCR/denpasa.png"

# ==========================================
# 1. 문단 박스 찾기 (OpenCV)
# ==========================================
def get_layout_boxes(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    h, w = image.shape[:2]
    k_w = max(int(w * 0.05), 15)
    k_h = max(int(h * 0.02), 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, k_h))
    
    dilated = cv2.dilate(binary, kernel, iterations=3)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    layout_boxes = []
    for cnt in contours:
        x, y, w_rect, h_rect = cv2.boundingRect(cnt)
        if w_rect * h_rect < (w * h * 0.005): continue
        layout_boxes.append([x, y, x+w_rect, y+h_rect])
        
    layout_boxes.sort(key=lambda r: (int(r[1] / (h*0.05)), r[0]))
    return layout_boxes

# ==========================================
# 2. [핵심 수정] 딕셔너리 접근 방식 적용 🔥
# ==========================================
def extract_data_smart(result_item):
    """
    OCRResult 객체를 딕셔너리처럼 취급하여 데이터를 꺼냅니다.
    """
    extracted_data = []
    
    # 1. 먼저 이 객체가 어떤 키(Key)를 가지고 있는지 확인 (디버깅용)
    # keys() 메서드가 있다면 호출
    keys = []
    if hasattr(result_item, 'keys'):
        keys = list(result_item.keys())
        print(f"🔑 [DEBUG] 객체 내부 키 목록: {keys}")
    
    # 2. 데이터 꺼내기 (딕셔너리 접근법: ['key'])
    try:
        # PaddleX 최신 구조: rec_texts, dt_polys
        # getattr 대신 item['key'] 방식을 씁니다.
        rec_texts = result_item['rec_texts'] if 'rec_texts' in keys else None
        dt_polys = result_item['dt_polys'] if 'dt_polys' in keys else None
        
        # 만약 rec_texts가 없다면, 'res'나 다른 키에 숨어있는지 확인
        if rec_texts is None and 'res' in keys:
             print("⚠️ 'res' 키 내부 탐색 중...")
             res_data = result_item['res']
             # 재귀적으로 다시 파싱
             return extract_data_smart(res_data)

        if rec_texts is not None and dt_polys is not None:
            count = len(rec_texts)
            print(f"✅ 데이터 발견! 총 {count}개의 텍스트 항목")
            
            for i in range(count):
                text = rec_texts[i]
                bbox = dt_polys[i]
                
                # Numpy 변환
                if hasattr(bbox, 'tolist'): bbox = bbox.tolist()
                
                extracted_data.append({
                    'text': text,
                    'bbox': bbox
                })
            return extracted_data

    except Exception as e:
        print(f"⚠️ 데이터 추출 중 에러 발생: {e}")

    # 3. 만약 위 방식도 실패하면, 기존 리스트 방식 시도 (호환성)
    if isinstance(result_item, list):
         # [bbox, (text, score)]
         try:
             bbox = result_item[0]
             text_obj = result_item[1]
             text = text_obj[0] if isinstance(text_obj, (list, tuple)) else str(text_obj)
             return [{'text': text, 'bbox': bbox}]
         except:
             pass

    return []

def main():
    print("="*50)
    print(f"🔓 OCR Dictionary Access Mode: {IMAGE_PATH}")
    print("="*50)

    if not os.path.exists(IMAGE_PATH):
        print("❌ 파일 없음")
        return

    image = cv2.imread(IMAGE_PATH)
    if image is None: return

    # 1. OCR 수행
    print("✓ OCR 수행 중...")
    ocr = PaddleOCR(lang='korean', use_angle_cls=True)
    
    # PaddleX 객체 반환
    result = ocr.ocr(image)

    # 2. 데이터 추출
    flat_data = []
    
    # result 자체가 리스트임
    if isinstance(result, list):
        for item in result:
            # item이 바로 그 OCRResult 객체임
            data = extract_data_smart(item)
            if data:
                flat_data.extend(data)
            else:
                # 혹시 리스트 안에 리스트가 있는 구조라면?
                if isinstance(item, list):
                    for sub in item:
                        flat_data.extend(extract_data_smart(sub))

    if not flat_data:
        print("❌ 데이터 추출 최종 실패.")
        return

    print(f"  >> 🎉 최종 {len(flat_data)}개의 텍스트 확보 완료!")

    # 3. 매칭 (Mapping)
    layout_boxes = get_layout_boxes(image)
    final_output = []
    for i, box in enumerate(layout_boxes):
        final_output.append({'id': i+1, 'bbox': box, 'texts': []})
    
    orphan_texts = []

    for item in flat_data:
        text = item['text']
        bbox = item['bbox']
        
        # 좌표 변환
        pts = np.array(bbox, dtype=np.float32)
        if pts.size == 8: pts = pts.reshape(4, 2)
        
        cx = np.mean(pts[:, 0])
        cy = np.mean(pts[:, 1])
        
        matched = False
        for section in final_output:
            sx1, sy1, sx2, sy2 = section['bbox']
            if sx1 <= cx <= sx2 and sy1 <= cy <= sy2:
                section['texts'].append({'text': text, 'cx': cx, 'cy': cy})
                matched = True
                break
        
        if not matched:
            orphan_texts.append({'text': text, 'cx': cx, 'cy': cy})

    # 4. 결과 정리 및 출력
    json_data = []
    
    print("\n📜 [추출된 내용 미리보기]")
    for section in final_output:
        texts = section['texts']
        if not texts: continue

        # 정렬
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
        
        json_data.append({
            'block_id': section['id'],
            'content': full_content
        })
        print(f"[구역 {section['id']}] {full_content[:40]}...")

    if orphan_texts:
        orphan_texts.sort(key=lambda x: x['cy'])
        content = " ".join([t['text'] for t in orphan_texts])
        json_data.append({'block_id': 'others', 'content': content})

    # 저장
    json_path = f"final_fixed_{os.path.basename(IMAGE_PATH)}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, ensure_ascii=False, indent=4)

    print("\n" + "="*50)
    print(f"💾 JSON 저장됨: {json_path}")
    print("👉 이제 진짜 끝났습니다. JSON 확인해보세요!")

if __name__ == "__main__":
    main()
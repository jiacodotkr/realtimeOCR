import os
# 리눅스 환경 Qt 오류 방지
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
import json
from paddleocr import PaddleOCR

# ===== 설정 =====
IMAGE_PATH = "/home/intel/Documents/medibuddy/OCR/denpasa.png"

def analyze_layout_with_opencv(image):
    """
    [순수 알고리즘] AI 모델 없이 OpenCV만으로 문서 구조(단락/표)를 쪼갭니다.
    원리: 글자들을 흐릿하게 번지게(Dilation) 만들어서 덩어리를 찾습니다.
    """
    if image is None: return []
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 1. 이진화 (글자: 백색, 배경: 흑색)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 2. 형태학적 팽창 (Dilation) - 글자 뭉개기 기술
    h, w = image.shape[:2]
    
    # 커널 크기: 가로를 더 길게 잡으면 같은 줄의 글자가 잘 뭉칩니다.
    # 이미지 크기에 비례해서 동적으로 설정 (매직 넘버 제거)
    k_w = max(int(w * 0.03), 15) 
    k_h = max(int(h * 0.015), 5)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, k_h))
    dilated = cv2.dilate(binary, kernel, iterations=3)

    # 3. 덩어리(Contours) 찾기
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 4. 박스 추출 및 정렬
    regions = []
    for cnt in contours:
        x, y, w_rect, h_rect = cv2.boundingRect(cnt)
        # 너무 작은 노이즈(점 등)는 무시
        if w_rect * h_rect < (w * h * 0.001): continue
        regions.append([x, y, x+w_rect, y+h_rect]) # [x1, y1, x2, y2]
    
    # [정렬 핵심]
    # 사람이 읽는 순서: 위->아래(Y) 우선, 그 다음 좌->우(X)
    # 단, Y좌표가 약간 달라도 같은 '줄'에 있으면 X순서로 읽어야 함.
    # 이를 위해 Y좌표를 50px 단위로 '퉁쳐서(Quantize)' 정렬합니다.
    regions = sorted(regions, key=lambda r: (int(r[1] / (h*0.05)), r[0]))
    
    return regions

def main():
    print("=" * 50)
    print(f"🛠️ Custom Layout OCR (No PPStructure): {IMAGE_PATH}")
    print("=" * 50)

    if not os.path.exists(IMAGE_PATH):
        print("❌ 파일이 없습니다.")
        return

    image = cv2.imread(IMAGE_PATH)
    if image is None:
        print("❌ 이미지 로드 실패")
        return

    # 1. 기본 PaddleOCR 엔진 로딩 (이건 작동한다고 하셨으니!)
    print("✓ OCR 엔진 로딩 중...")
    ocr = PaddleOCR(lang='korean', use_doc_orientation_classify=False)
    # show_log=False)

    # 2. 전체 텍스트 스캔 (좌표 무시하고 일단 다 읽음)
    print("✓ 텍스트 전체 스캔 중...")
    # ocr_result = ocr.ocr(image, cls=False)
    # 옵션을 싹 빼고 이미지만 넣으세요. (알아서 기본값으로 돌아갑니다)
    ocr_result = ocr.ocr(image)
    if not ocr_result or ocr_result[0] is None:
        print("⚠️ 감지된 텍스트가 없습니다.")
        raw_data = []
    else:
        raw_data = ocr_result[0]

    # 3. [핵심] OpenCV로 레이아웃 쪼개기 (표/단락 구분)
    print("✓ 레이아웃(구역) 분석 중...")
    layout_boxes = analyze_layout_with_opencv(image)
    print(f"  >> 총 {len(layout_boxes)}개의 구역(덩어리) 발견")

    # 4. 쪼갠 구역에 텍스트 집어넣기 (매칭)
# ... (위쪽 코드는 그대로) ...

    # 4. 텍스트 매칭 (여기가 수정되었습니다 🔥)
    final_structured_data = []

    for i, region in enumerate(layout_boxes):
        rx1, ry1, rx2, ry2 = region
        
        region_texts = []
        for item in raw_data:
            # item 구조 예시: [[ [x1,y1], [x2,y2], ... ], ("텍스트", score)]
            try:
                # [안전장치 1] 데이터가 비어있거나 형식이 이상하면 스킵
                if not item or len(item) < 2: continue
                
                bbox_raw = item[0]
                text_str = item[1][0]
                
                # [안전장치 2] 좌표 데이터를 강제로 표준 Numpy 형식(2차원)으로 변환
                bbox_points = np.array(bbox_raw, dtype=np.float32)
                
                # 혹시 1차원(flat)으로 들어왔다면 2차원(4x2)으로 펴주기
                if bbox_points.ndim == 1 and bbox_points.size >= 2:
                    # 점이 짝수개라면 (x,y) 쌍으로 reshape 시도
                    if bbox_points.size % 2 == 0:
                        bbox_points = bbox_points.reshape(-1, 2)
                
                # 여전히 2차원이 아니거나 점이 없으면 패스
                if bbox_points.ndim != 2 or bbox_points.shape[0] == 0:
                    continue

                # 중심점 계산 (이제 안전함)
                cx = np.mean(bbox_points[:, 0])
                cy = np.mean(bbox_points[:, 1])
                
                # 글자 중심이 구역 안에 있으면 포함
                if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                    region_texts.append({'text': text_str, 'cx': cx, 'cy': cy})
                    
            except Exception as e:
                # 하나가 에러나도 멈추지 않고 다음 글자로 넘어감 (로그만 출력)
                # print(f"⚠️ 좌표 변환 중 무시된 항목: {e}") 
                continue
        
        if not region_texts: continue

        # [정렬 로직] 구역 내부: 줄 단위(Y) -> 좌우(X)
        region_texts.sort(key=lambda k: k['cy'])
        
        sorted_lines = []
        if region_texts:
            current_line = [region_texts[0]]
            for j in range(1, len(region_texts)):
                curr = region_texts[j]
                prev = current_line[-1]
                
                # Y좌표 차이가 20px 이내면 같은 줄
                if abs(curr['cy'] - prev['cy']) < 20: 
                    current_line.append(curr)
                else:
                    # 줄 바뀜 -> X축 정렬 후 저장
                    current_line.sort(key=lambda k: k['cx'])
                    sorted_lines.extend(current_line)
                    current_line = [curr]
            # 마지막 줄 처리
            current_line.sort(key=lambda k: k['cx'])
            sorted_lines.extend(current_line)
        
        full_text = " ".join([t['text'] for t in sorted_lines])
        
        print(f"\n[구역 {i+1}]")
        # 텍스트가 너무 길면 잘라서 보여주기
        preview = full_text[:50] + "..." if len(full_text) > 50 else full_text
        print(f"  📝 {preview}")
        
        final_structured_data.append({
            'region_id': i+1,
            'bbox': region,
            'content': full_text
        })

    # ... (아래쪽 저장 코드는 그대로) ...
    # 5. 결과 저장
    json_path = f"final_result_{os.path.basename(IMAGE_PATH)}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(final_structured_data, f, ensure_ascii=False, indent=4)
    
    print(f"\n💾 저장 완료: {json_path}")

    # 6. 시각화 (구역 확인용)
    vis_img = image.copy()
    for item in final_structured_data:
        x1, y1, x2, y2 = item['bbox']
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis_img, str(item['region_id']), (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    
    cv2.imwrite(f"vis_layout_{os.path.basename(IMAGE_PATH)}", vis_img)
    print("✓ 시각화 이미지 저장됨")

if __name__ == "__main__":
    main()
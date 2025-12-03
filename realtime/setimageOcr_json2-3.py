#paddle structure 쓰는 방식, =실패=

import os
import cv2
import json
import numpy as np

# 설치된 PaddleOCR 버전에 따라 불러오는 이름이 다를 수 있어, 순서대로 시도
try:
    from paddleocr import PPStructureV3 as PPStructure
    from paddleocr import draw_structure_result, save_structure_res
except ImportError:
    # 혹시라도 V3가 없는 구버전일 경우를 대비한 최후의 안전장치
    from paddleocr import PPStructure, draw_structure_result, save_structure_res

# 리눅스 환경 설정
os.environ["QT_QPA_PLATFORM"] = "xcb"

# ===== 설정 =====
IMAGE_PATH = "/home/intel/Documents/medibuddy/OCR/denpasa.png"
OUTPUT_FOLDER = "./output"

def main():
    print("=" * 50)
    print(f"🧠 AI 문서 구조 분석 시작 (PP-Structure): {IMAGE_PATH}")
    print("=" * 50)

    if not os.path.exists(IMAGE_PATH):
        print("❌ 파일 없음")
        return

    image = cv2.imread(IMAGE_PATH)

    # 1. PP-Structure 엔진 초기화
    # table=False: 표 내부의 구조(html)까지 분석할 필요 없다면 False (속도 향상)
    # layout=True: 레이아웃 분석(Header, Text, Figure 구분) 활성화
    print("✓ 구조 분석 엔진 로딩 중...")
    engine = PPStructure(
        show_log=True,
        image_orientation=True,
        lang='korean',
        layout=True,      # 핵심: 레이아웃 분석 켜기
        table=True,       # 핵심: 표 구조 분석 켜기 (표를 html/excel로 만들어줌)
        ocr=True          # 텍스트 내용도 읽기
    )

    # 2. 예측 실행
    print("✓ 구조 분석 및 OCR 수행 중... (시간이 좀 걸립니다)")
    # PP-Structure는 경로를 넣어도 되고, 이미지를 넣어도 됩니다.
    result = engine(image)

    # 3. 결과 정리 (사람이 읽는 순서대로 이미 정렬되어 나옵니다!)
    # result는 리스트 형태이며, 위->아래, 좌->우 순서로 영역이 담겨있습니다.
    
    print(f"\n✓ 총 {len(result)}개의 영역(Region)이 감지되었습니다.")
    
    structured_data = []
    full_text_content = ""

    for i, region in enumerate(result):
        # region['type']: 'header', 'text', 'table', 'figure', 'footer' 등
        # region['res']: OCR 결과 (텍스트 및 좌표) 또는 표 HTML
        # region['bbox']: 해당 영역의 좌표
        
        rtype = region['type']
        bbox = region['bbox']
        
        print(f"\n[Region {i+1}] 타입: {rtype.upper()}")
        
        region_text = ""
        
        if rtype == 'table':
            # 표인 경우 html 구조가 들어있음
            print(f"  >> 표 구조가 감지되었습니다. (HTML 변환 가능)")
            region_text = "[표 데이터 포함]"
            # 표 내부 텍스트만 긁어오고 싶다면:
            if 'res' in region and 'html' not in region['res']:
                 # OCR 텍스트 리스트 합치기
                 texts = [line['text'] for line in region['res']]
                 region_text = " ".join(texts)
        else:
            # 일반 텍스트(header, body 등)
            # region['res'] 안에 OCR 결과가 들어있음
            if isinstance(region['res'], list):
                texts = [line['text'] for line in region['res']]
                region_text = " ".join(texts)
                print(f"  >> 내용: {region_text[:50]}..." if len(region_text)>50 else f"  >> 내용: {region_text}")

        # 전체 텍스트 합치기 (이제야 비로소 책 읽듯이 읽힙니다)
        full_text_content += region_text + "\n\n"
        
        structured_data.append({
            'index': i,
            'type': rtype,
            'bbox': bbox,
            'content': region_text
        })

    # 4. 결과 저장 (JSON)
    json_path = f"structure_result_{os.path.basename(IMAGE_PATH)}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(structured_data, f, ensure_ascii=False, indent=4)
    print(f"\n✓ 구조화된 데이터 저장됨: {json_path}")
    
    # 5. [보너스] 텍스트 파일로 '읽는 순서대로' 저장
    txt_path = f"readable_text_{os.path.basename(IMAGE_PATH)}.txt"
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(full_text_content)
    print(f"✓ 읽기 편한 텍스트 저장됨: {txt_path}")

    # 6. 시각화 (영역별로 박스 그려서 저장)
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
        
    save_structure_res(result, OUTPUT_FOLDER, os.path.basename(IMAGE_PATH).split('.')[0])
    print(f"✓ 시각화 결과 저장 폴더: {OUTPUT_FOLDER}")
    
    # 결과 이미지 하나 띄우기 (옵션)
    # PP-Structure 저장 함수는 폴더에 여러 이미지를 생성하므로 여기서는 생략하거나
    # 직접 구현해야 합니다. 확인은 저장된 폴더에서 하세요!

if __name__ == "__main__":
    main()
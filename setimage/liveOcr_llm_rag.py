import cv2
from paddleocr import PaddleOCR
import time
import numpy as np

def simple_medicine_detector():
    """
    라즈베리파이용 경량 약품 탐지 시스템
    """
    # OCR 초기화 (한국어)
    ocr = PaddleOCR(
        use_angle_cls=True,
        lang='korean'
    )
    
    # 웹캠 열기
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("약품 탐지 시작 (종료: ESC)")
    frame_count = 0
    process_interval = 10  # 10프레임마다 처리
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 일정 간격으로만 OCR 실행 (성능 최적화)
        if frame_count % process_interval == 0:
            try:
                start_time = time.time()
                
                # OCR 실행 - cls 파라미터 제거!
                result = ocr.ocr(frame)
                
                # 결과 표시
                if result and result[0]:
                    print(f"\n[Frame {frame_count}]")
                    for line in result[0]:
                        box = line[0]
                        text = line[1][0]
                        score = line[1][1]
                        
                        if score > 0.5:
                            # 박스 그리기
                            pts = np.array([[int(p[0]), int(p[1])] for p in box])
                            cv2.polylines(frame, [pts], True, 
                                        (0, 255, 0), 2)
                            
                            # 텍스트 출력
                            print(f"  {text} (신뢰도: {score:.2f})")
                
                elapsed = time.time() - start_time
                print(f"처리 시간: {elapsed:.2f}초")
                
            except Exception as e:
                print(f"오류: {e}")
        
        # FPS 표시
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 화면 표시
        cv2.imshow('Medicine Detector', frame)
        
        # ESC 키로 종료
        if cv2.waitKey(1) == 27:
            break
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    simple_medicine_detector()

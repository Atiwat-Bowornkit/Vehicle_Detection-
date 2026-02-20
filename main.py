import cv2
from ultralytics import YOLO

# 1. โหลดโมเดล YOLOv8 (ใช้รุ่น n หรือ nano เพื่อความรวดเร็วในการรันแบบ Real-time)
model = YOLO('yolov8n.engine',task='detect')

# 2. เปิดวิดีโอหรือกล้อง (เปลี่ยนเป็น URL ของ RTSP ได้ เช่น 'rtsp://admin:pass@ip:port/stream')
cap = cv2.VideoCapture('test_video.mp4') # สมมติว่าใช้ไฟล์วิดีโอทดสอบ

# พิกัดของเส้นสมมติ (Line Crossing) สำหรับนับจำนวน [x1, y1, x2, y2]
# ปรับแกน Y ให้ตรงกับตำแหน่งถนนในกล้อง CCTV ของคุณ
LINE_START = (0, 300) 
LINE_END = (1000, 300)

# ตัวแปรสำหรับเก็บข้อมูลการนับและตำแหน่งก่อนหน้า
vehicle_counts = {'car_in': 0, 'car_out': 0}
tracked_objects = {} # เก็บ {id: previous_center_y}



# ตั้งค่าตัวแปรเก็บจำนวนรถให้ครบทุกประเภท
# เก็บแค่ยอดรวม เข้า และ ออก
vehicle_counts = {'total_in': 0, 'total_out': 0}
# แปลงรหัส Class ID เป็นชื่อเรียก
 


while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 3. รัน YOLOv8 Tracking
    # classes=[2, 3] คือคลาสของ COCO dataset (2 = car, 3 = motorcycle)
    # persist=True คือให้จำ ID ของ object ไว้ในเฟรมถัดๆ ไป
    # เพิ่ม 1 (จักรยาน), 5 (รถบัส), 7 (รถบรรทุก) เข้าไป
    # 1=จักรยาน, 2=รถยนต์, 3=มอเตอร์ไซค์, 5=รถบัส, 7=รถบรรทุก
    # 2=รถยนต์, 3=มอเตอร์ไซค์
    results = model.track(frame, classes=[2, 3], persist=True, tracker="bytetrack.yaml")

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy() # พิกัดกรอบ [x1, y1, x2, y2]
        track_ids = results[0].boxes.id.int().cpu().tolist() # ID ของรถ
        class_ids = results[0].boxes.cls.int().cpu().tolist() # ประเภทรถ (2 หรือ 3)

        for box, track_id, class_id in zip(boxes, track_ids, class_ids):
            x1, y1, x2, y2 = map(int, box)
            
            # หาจุดกึ่งกลางของรถ (Center Point)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            # กำหนดชื่อประเภทรถ
            # ดึงชื่อรถตาม class_id ถ้าไม่เจอให้ใส่ "unknown"
            # ดึงชื่อรถจากโมเดล YOLO โดยตรง (เช่น 'car', 'truck', 'bus')
            vehicle_type = model.names[int(class_id)]

            # 4. ลอจิกการนับจำนวน (Line Crossing Logic)
            # 4. ลอจิกการนับจำนวน (Line Crossing Logic) - นับรวมยอด
            if track_id in tracked_objects:
                prev_cy = tracked_objects[track_id]
                line_y = LINE_START[1]

                # เช็คขาเข้า (ข้ามเส้นจากบนลงล่าง)
                if prev_cy < line_y and cy >= line_y:
                    vehicle_counts['total_in'] += 1
                    print(f"[VEHICLE] IN Detected! ID: {track_id} | Total IN: {vehicle_counts['total_in']}")

                # เช็คขาออก (ข้ามเส้นจากล่างขึ้นบน)
                elif prev_cy > line_y and cy <= line_y:
                    vehicle_counts['total_out'] += 1
                    print(f"[VEHICLE] OUT Detected! ID: {track_id} | Total OUT: {vehicle_counts['total_out']}")

            # อัปเดตตำแหน่งปัจจุบันเพื่อใช้เทียบในเฟรมหน้า
            tracked_objects[track_id] = cy

            # วาดกรอบและจุดกึ่งกลางบนภาพ
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"{vehicle_type} ID:{track_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            # === เพิ่มบล็อกนี้เพื่อเคลียร์ Memory รถที่ออกจากกล้องไปแล้ว ===
    if results[0].boxes.id is not None:
        current_track_ids = results[0].boxes.id.int().cpu().tolist()
        # หา ID ที่อยู่ใน tracked_objects แต่ไม่อยู่ในเฟรมปัจจุบัน แล้วลบออก
        for old_id in list(tracked_objects.keys()):
            if old_id not in current_track_ids:
                del tracked_objects[old_id]

    # 5. วาดเส้นนับและแสดงผลตัวเลขบนหน้าจอ
    
    # แสดง Text สรุปจำนวน
  # สร้างข้อความสรุปขาเข้า และ ขาออก แบบอัตโนมัติ
    # 5. วาดเส้นนับและแสดงผลตัวเลขบนหน้าจอ
    cv2.line(frame, LINE_START, LINE_END, (255, 0, 0), 3)
    
    # แสดง Text สรุปจำนวนรวม
    count_text_in = f"TOTAL IN: {vehicle_counts['total_in']}"
    count_text_out = f"TOTAL OUT: {vehicle_counts['total_out']}"
    
    cv2.putText(frame, count_text_in, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
    cv2.putText(frame, count_text_out, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)
    cv2.imshow("Vehicle Detection", frame)

    # กด 'q' เพื่อออก
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
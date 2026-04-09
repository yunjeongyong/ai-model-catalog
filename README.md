# AI Model Catalog

AI 기반 영상 분석 모델 데모 코드 모음

## Project Structure

```
ai-model-catalog/
├── README.md
└── models/
    ├── M01_pedestrian_flow_counting.py
    ├── M02_vehicle_flow_counting.py
    ├── M03_ppe_compliance.py
    ├── M04_equipment_jam.py
    ├── M05_fall_collapse.py
    ├── M06_restricted_zone_intrusion.py
    ├── M07_warehouse_fire.py
    ├── M08_jaywalking.py
    ├── M09_illegal_parking.py
    ├── M10_worker_collision.py
    ├── M11_crowd_density.py
    ├── M14_nature_reserve_intrusion.py
    ├── M15_stacked_material_collapse.py
    ├── M16_patient_elopement.py
    ├── M19_warehouse_intrusion.py
    ├── M20_construction_hazard_zone.py
    ├── M21_lane_vehicle_intrusion.py
    ├── M30_forklift_worker_collision.py
    ├── M50_restricted_zone_intrusion.py
    ├── M51_equipment_radius_intrusion.py
    ├── M52_afterhours_intrusion.py
    ├── M53_controlled_area_dwell.py
    ├── M55_work_area_exit.py
    ├── M62_manufacturing_worker_falloff.py
    ├── M63_manufacturing_mobile_use.py
    ├── M64_worker_equipment_collision.py
    └── M65_grayscale_ir_falldown.py
```

## Models

| Model | Name | Script | Detection | Tracking |
|-------|------|--------|-----------|----------|
| M-01 | 사람 통행량 분석 | `M01_pedestrian_flow_counting.py` | RF-DETR | - |
| M-02 | 차량 통행량 분석 | `M02_vehicle_flow_counting.py` | YOLOv12l | - |
| M-03 | 제조 안전보호구 착용 준수 감지 | `M03_ppe_compliance.py` | RF-DETR | - |
| M-04 | 제조 설비 끼임 감지 | `M04_equipment_jam.py` | YOLOv12l + Pose | - |
| M-05 | 작업자 낙상·쓰러짐 감지 | `M05_fall_collapse.py` | YOLOv12l + Pose | - |
| M-06 | 제한 설비 구역 침입 감지 | `M06_restricted_zone_intrusion.py` | YOLOv12l | - |
| M-07 | 물류 창고 화재 검출 | `M07_warehouse_fire.py` | RF-DETR | - |
| M-08 | 무단횡단 감지 | `M08_jaywalking.py` | YOLOv12l | - |
| M-09 | 불법주정차 감지 | `M09_illegal_parking.py` | YOLOv12l | - |
| M-10 | 작업자 충돌 감지 | `M10_worker_collision.py` | RF-DETR + Pose | - |
| M-11 | 인파 밀집 위험도 감지 | `M11_crowd_density.py` | RF-DETR | - |
| M-14 | 자연 보호 구역 침입 감지 | `M14_nature_reserve_intrusion.py` | YOLOv12l | - |
| M-15 | 적재물 쓰러짐 감지 | `M15_stacked_material_collapse.py` | SAM3 | - |
| M-16 | 환자 무단 이탈 감지 | `M16_patient_elopement.py` | YOLOv12l | - |
| M-19 | 창고 제한구역 침입 감지 | `M19_warehouse_intrusion.py` | YOLOv12l | - |
| M-20 | 건설 위험구역 무단 접근 감지 | `M20_construction_hazard_zone.py` | SAM3 | - |
| M-21 | 차로·전용구역 불법 진입 감지 | `M21_lane_vehicle_intrusion.py` | YOLOv12l | ByteTrack |
| M-30 | 제조 지게차-작업자 충돌 위험 감지 | `M30_forklift_worker_collision.py` | SAM3 + YOLOv12l | ByteTrack |
| M-50 | 설비 접근 금지 구역 침입 경보 | `M50_restricted_zone_intrusion.py` | YOLOv12l | Optical Flow |
| M-51 | 장비 작업반경 접근 금지 구역 침입 경보 | `M51_equipment_radius_intrusion.py` | YOLOv12l | - |
| M-52 | 야간 출입 제한 구역 무단 진입 경보 | `M52_afterhours_intrusion.py` | YOLOv12l | Optical Flow |
| M-53 | 출입 통제 구역 장시간 체류 감지 | `M53_controlled_area_dwell.py` | YOLOv12l | ByteTrack |
| M-55 | 작업 구역 이탈/경계 통과 감지 경보 | `M55_work_area_exit.py` | YOLOv12l | - |
| M-62 | 제조 현장 작업자 추락 감지 | `M62_manufacturing_worker_falloff.py` | YOLOv12l + Pose | - |
| M-63 | 제조 현장 내 휴대폰 사용 감지 | `M63_manufacturing_mobile_use.py` | SAM3 + Pose | - |
| M-64 | 제조 현장 내 작업자-설비 충돌 | `M64_worker_equipment_collision.py` | SAM3 | - |
| M-65 | 흑백/IR 영상 쓰러짐 감지 | `M65_grayscale_ir_falldown.py` | SAM3 + Pose | - |

## Requirements

- Python 3.10+
- PyTorch 2.x (CUDA)
- ultralytics (YOLOv12)
- RF-DETR (M-01, M-03, M-07, M-10, M-11)
- SAM3 (M-15, M-20, M-30, M-63, M-64, M-65)
- OpenCV, Pillow, NumPy

## Usage

```bash
# YOLO-based models
python models/M16_patient_elopement.py \
    --video <input.mp4> \
    --polygon-json <roi.json> \
    --model /path/to/yolov12l.pt

# SAM3-based models
python models/M20_construction_hazard_zone.py \
    --video <input.mp4> \
    --polygon-json <roi.json> \
    --sam3-ckpt /path/to/sam3.pt

# RF-DETR-based models
python models/M01_pedestrian_flow_counting.py \
    --video <input.mp4> \
    --polygon-json <roi.json>
```

## Model Specs

| Model | Name | Parameters (M) | VRAM (GB) | GFLOPs | Min FPS | Rec. FPS |
|-------|------|:-:|:-:|:-:|:-:|:-:|
| M-01 | 사람 통행량 분석 | 33.90 | 2.50 | 90 | 10 | 25 |
| M-02 | 차량 통행량 분석 | 26.45 | 4.00 | 89.7 | 10 | 25 |
| M-03 | 제조 안전보호구 착용 준수 감지 | 32.20 | 3.60 | 38.5 | 10 | 25 |
| M-04 | 제조 설비 끼임 감지 | 40.42 | 4.00 | 75 | 10 | 25 |
| M-05 | 작업자 낙상·쓰러짐 감지 | 40.42 | 4.00 | 75 | 10 | 25 |
| M-06 | 제한 설비 구역 침입 감지 | 26.84 | 1.50 | 73 | 10 | 25 |
| M-07 | 물류 창고 화재 검출 | 33.90 | 2.50 | 90 | 10 | 25 |
| M-08 | 무단횡단 감지 | 26.45 | 4.00 | 89.7 | 10 | 25 |
| M-09 | 불법주정차 감지 | 26.45 | 4.00 | 89.7 | 10 | 25 |
| M-10 | 작업자 충돌 감지 | 213.26 | 4.00 | 75 | 10 | 25 |
| M-11 | 인파 밀집 위험도 감지 | 33.90 | 2.50 | 90 | 10 | 25 |
| M-14 | 자연 보호 구역 침입 감지 | 26.45 | 0.93 | 89.7 | 10 | 25 |
| M-15 | 적재물 쓰러짐 감지 | 840.51 | 3.46 | 350 | 5 | 12 |
| M-16 | 환자 무단 이탈 감지 | 26.45 | 0.93 | 89.7 | 10 | 25 |
| M-19 | 창고 제한구역 침입 감지 | 26.45 | 0.93 | 89.7 | 10 | 25 |
| M-20 | 건설 위험구역 무단 접근 감지 | 840.51 | 3.46 | 350 | 5 | 12 |
| M-21 | 차로·전용구역 불법 진입 감지 | 26.45 | 1.05 | 89.7 | 10 | 25 |
| M-30 | 제조 지게차-작업자 충돌 위험 감지 | 866.96 | 4.50 | 439.7 | 5 | 12 |
| M-50 | 설비 접근 금지 구역 침입 경보 | 26.45 | 1.02 | 89.7 | 10 | 25 |
| M-51 | 장비 작업반경 접근 금지 구역 침입 경보 | 26.45 | 0.93 | 89.7 | 10 | 25 |
| M-52 | 야간 출입 제한 구역 무단 진입 경보 | 26.45 | 1.02 | 89.7 | 10 | 25 |
| M-53 | 출입 통제 구역 장시간 체류 감지 | 26.45 | 1.05 | 89.7 | 10 | 25 |
| M-55 | 작업 구역 이탈/경계 통과 감지 경보 | 26.45 | 0.93 | 89.7 | 10 | 25 |
| M-62 | 제조 현장 작업자 추락 감지 | 840.51 | 3.46 | 350 | 5 | 12 |
| M-63 | 제조 현장 내 휴대폰 사용 감지 | 840.51 | 3.46 | 350 | 5 | 12 |
| M-64 | 제조 현장 내 작업자-설비 충돌 | 840.51 | 3.46 | 350 | 5 | 12 |
| M-65 | 흑백/IR 영상 쓰러짐 감지 | 840.51 | 3.46 | 350 | 5 | 12 |

# PEMS04: dự báo flow, occupancy và speed

Dữ liệu gồm 16,992 tick 5 phút × 307 cảm biến. Train dùng 70% đầu, validation 15% tiếp theo, test 15% cuối. Fit bằng 500 train origin như Lambda pipeline; đánh giá trên toàn bộ 2,537 test origin hợp lệ, theo thứ tự thời gian.

Input của các mô hình dùng đúng `feature_matrix()` 26 trường của `StatefulForecaster`, dựng từ 13 tick liên tiếp đến origin. Ba target là các kênh PEMS04 gốc tại tương lai: flow (vehicles/5 min), occupancy (fraction 0–1), speed (mph). Mỗi target được dự báo ở 15/30/60 phút. Các target chỉ dùng làm nhãn, không đưa dữ liệu tại thời điểm tương lai vào input.

Ridge là mô hình tham chiếu được fit lại với cùng feature và 9 output, không phải model.joblib density đang chạy. STID-lite dự báo trực tiếp 9 output qua MLP chung và embedding cảm biến; LightGBM dùng 9 model riêng (mỗi metric × horizon). Persistence giữ nguyên giá trị từng kênh ở origin.

## Kết quả

MAE/RMSE dùng đơn vị của metric. Occupancy MAE 0,01 tương đương 1 điểm phần trăm.

### flow (vehicles / 5 min)

| Horizon | Method | MAE | RMSE | WAPE | R² | Samples |
|---:|---|---:|---:|---:|---:|---:|
| 15 min | Ridge (refit for raw metrics) | 22.8706 | 35.8306 | 10.27% | 0.9505 | 778,859 |
| 15 min | STID-lite (Lambda features) | 24.3132 | 37.1478 | 10.91% | 0.9468 | 778,859 |
| 15 min | LightGBM (Lambda features) | 22.4531 | 35.8930 | 10.08% | 0.9503 | 778,859 |
| 15 min | Persistence | 25.5201 | 40.2142 | 11.46% | 0.9376 | 778,859 |
| 30 min | Ridge (refit for raw metrics) | 27.5044 | 42.3939 | 12.35% | 0.9307 | 778,859 |
| 30 min | STID-lite (Lambda features) | 27.9480 | 42.1361 | 12.54% | 0.9315 | 778,859 |
| 30 min | LightGBM (Lambda features) | 25.4409 | 40.3933 | 11.42% | 0.9370 | 778,859 |
| 30 min | Persistence | 31.2921 | 47.7466 | 14.05% | 0.9120 | 778,859 |
| 60 min | Ridge (refit for raw metrics) | 36.7902 | 55.1832 | 16.51% | 0.8825 | 778,859 |
| 60 min | STID-lite (Lambda features) | 35.6105 | 52.8131 | 15.98% | 0.8923 | 778,859 |
| 60 min | LightGBM (Lambda features) | 30.6412 | 48.3051 | 13.75% | 0.9099 | 778,859 |
| 60 min | Persistence | 44.1352 | 64.8424 | 19.81% | 0.8377 | 778,859 |

### occupancy (fraction (0–1))

| Horizon | Method | MAE | RMSE | WAPE | R² | Samples |
|---:|---|---:|---:|---:|---:|---:|
| 15 min | Ridge (refit for raw metrics) | 0.0087 | 0.0203 | 15.37% | 0.8459 | 778,859 |
| 15 min | STID-lite (Lambda features) | 0.0094 | 0.0206 | 16.64% | 0.8423 | 778,859 |
| 15 min | LightGBM (Lambda features) | 0.0087 | 0.0215 | 15.37% | 0.8276 | 778,859 |
| 15 min | Persistence | 0.0093 | 0.0218 | 16.41% | 0.8233 | 778,859 |
| 30 min | Ridge (refit for raw metrics) | 0.0108 | 0.0250 | 19.17% | 0.7672 | 778,859 |
| 30 min | STID-lite (Lambda features) | 0.0112 | 0.0250 | 19.87% | 0.7676 | 778,859 |
| 30 min | LightGBM (Lambda features) | 0.0102 | 0.0255 | 18.06% | 0.7584 | 778,859 |
| 30 min | Persistence | 0.0116 | 0.0273 | 20.61% | 0.7212 | 778,859 |
| 60 min | Ridge (refit for raw metrics) | 0.0143 | 0.0308 | 25.42% | 0.6461 | 778,859 |
| 60 min | STID-lite (Lambda features) | 0.0142 | 0.0305 | 25.19% | 0.6525 | 778,859 |
| 60 min | LightGBM (Lambda features) | 0.0124 | 0.0314 | 22.02% | 0.6333 | 778,859 |
| 60 min | Persistence | 0.0162 | 0.0356 | 28.64% | 0.5282 | 778,859 |

### speed (mph)

| Horizon | Method | MAE | RMSE | WAPE | R² | Samples |
|---:|---|---:|---:|---:|---:|---:|
| 15 min | Ridge (refit for raw metrics) | 1.6327 | 3.2402 | 2.58% | 0.8626 | 778,859 |
| 15 min | STID-lite (Lambda features) | 1.7706 | 3.2968 | 2.80% | 0.8578 | 778,859 |
| 15 min | LightGBM (Lambda features) | 1.5870 | 3.3015 | 2.51% | 0.8574 | 778,859 |
| 15 min | Persistence | 1.6528 | 3.4102 | 2.62% | 0.8478 | 778,859 |
| 30 min | Ridge (refit for raw metrics) | 2.1996 | 4.4801 | 3.48% | 0.7373 | 778,859 |
| 30 min | STID-lite (Lambda features) | 2.2205 | 4.4330 | 3.51% | 0.7428 | 778,859 |
| 30 min | LightGBM (Lambda features) | 2.0118 | 4.4325 | 3.18% | 0.7429 | 778,859 |
| 30 min | Persistence | 2.1999 | 4.8232 | 3.48% | 0.6956 | 778,859 |
| 60 min | Ridge (refit for raw metrics) | 2.9829 | 5.8711 | 4.72% | 0.5488 | 778,859 |
| 60 min | STID-lite (Lambda features) | 2.9126 | 5.7769 | 4.61% | 0.5632 | 778,859 |
| 60 min | LightGBM (Lambda features) | 2.5154 | 5.5680 | 3.98% | 0.5942 | 778,859 |
| 60 min | Persistence | 2.9879 | 6.6620 | 4.73% | 0.4190 | 778,859 |

## Tóm tắt phương pháp theo target

| Metric | Horizon | MAE thấp nhất | WAPE thấp nhất | R² cao nhất |
|---|---:|---|---|---|
| flow | 15 min | LightGBM (Lambda features) (22.4531) | LightGBM (Lambda features) (10.08%) | Ridge (refit for raw metrics) (0.9505) |
| flow | 30 min | LightGBM (Lambda features) (25.4409) | LightGBM (Lambda features) (11.42%) | LightGBM (Lambda features) (0.9370) |
| flow | 60 min | LightGBM (Lambda features) (30.6412) | LightGBM (Lambda features) (13.75%) | LightGBM (Lambda features) (0.9099) |
| occupancy | 15 min | LightGBM (Lambda features) (0.0087) | LightGBM (Lambda features) (15.37%) | Ridge (refit for raw metrics) (0.8459) |
| occupancy | 30 min | LightGBM (Lambda features) (0.0102) | LightGBM (Lambda features) (18.06%) | STID-lite (Lambda features) (0.7676) |
| occupancy | 60 min | LightGBM (Lambda features) (0.0124) | LightGBM (Lambda features) (22.02%) | STID-lite (Lambda features) (0.6525) |
| speed | 15 min | LightGBM (Lambda features) (1.5870) | LightGBM (Lambda features) (2.51%) | Ridge (refit for raw metrics) (0.8626) |
| speed | 30 min | LightGBM (Lambda features) (2.0118) | LightGBM (Lambda features) (3.18%) | LightGBM (Lambda features) (0.7429) |
| speed | 60 min | LightGBM (Lambda features) (2.5154) | LightGBM (Lambda features) (3.98%) | LightGBM (Lambda features) (0.5942) |

## Độ trễ

Đo dựng feature online và inference cho đủ 307 cảm biến; không gồm Kafka/DB. Mean và p95 được tính trên toàn bộ test tick.

| Method | Feature mean/p95 (ms) | Model mean/p95 (ms) | End-to-end mean/p95/max (ms) |
|---|---:|---:|---:|
| Ridge refit | 0.442 / 0.596 | 0.605 / 0.824 | 1.047 / 1.349 / 3.920 |
| STID-lite | 0.442 / 0.596 | 0.694 / 0.943 | 1.136 / 1.457 / 3.422 |
| LightGBM | 0.442 / 0.596 | 10.960 / 12.947 | 11.402 / 13.452 / 31.865 |

## Thời gian huấn luyện

Thời gian đo trên máy chạy benchmark, fit với 500 origin train (153.500 dòng cảm biến × thời điểm).

| Bước | Thời gian |
|---|---:|
| Dựng feature train | 0,163 s |
| Ridge refit | 0,622 s |
| STID-lite, 6 epoch | 2,087 s |
| LightGBM, 9 model | 7,413 s |

## Kết luận và hướng dùng trong pipeline

LightGBM là ứng viên tốt nhất khi ưu tiên MAE/WAPE: nó đứng đầu cho flow ở cả ba horizon, speed ở cả ba horizon, và occupancy ở 30/60 phút. Ridge refit là mốc tốt cho occupancy 15 phút. STID-lite cho R² cao hơn ở occupancy 30/60 phút và có độ trễ thấp hơn LightGBM, nhưng thường không giảm MAE/WAPE tốt bằng LightGBM.
Nếu mục tiêu pipeline là sai số tuyệt đối/tương đối thấp, nên thử LightGBM cho flow/speed và occupancy 30/60 phút; giữ Ridge hoặc chọn LightGBM cho occupancy 15 phút tùy ưu tiên R² hay WAPE. Nếu cần một mô hình nhỏ, nhanh và cân bằng R² cho occupancy tầm xa, thử STID-lite ở 30/60 phút.
Đầu ra đã được ràng buộc vật lý: flow ≥ 0, occupancy trong [0,1], speed > 0. Các checkpoint là artifact thử nghiệm, chưa được nạp vào Docker predictor. Cần adapter trả về đủ 3 metric × 3 horizon theo đúng thứ tự cảm biến và shadow test trước khi chuyển đổi.
Latency không gồm Kafka/DB hoặc tải đồng thời. Metric được gộp trên cảm biến và test ticks, chưa phân tích theo từng sensor/giờ.

# Kiểm tra offline Option 4

Bản ghi này ghi các kiểm tra đã chạy khi triển khai, dùng mã nguồn local, fixture và dữ liệu PEMS04 lịch sử.

| Hạng mục | Kết quả |
|---|---|
| Bộ unit test hiện có | 38 test pass trên `.venv`, gồm cleaner, ingest và STID. |
| Fixture ứng dụng Option 4 | 269 trạm và 14 tick giả lập. Kiểm tra flow bằng 0, trạm bị thiếu, solver junction, duplicate file, lưu forecast, khôi phục cửa sổ 13 tick và đọc API. Kafka và MongoDB được giả lập trong bộ nhớ. |
| Fixture Spark | Spark 3.5.9 local trên JDK 17. Kiểm tra chuẩn hóa, window event time, seasonal fallback, pivot/unpivot, UDF và custom aggregation. Thu output DataFrame trong RAM khi kiểm tra transformations vì Windows thiếu winutils cho ghi Parquet. |
| Kiểm tra cấu hình | Python compile, JavaScript syntax, shell syntax và render Kubernetes Kustomize. |
| Model | Bundle NumPy `stid-hybrid-2` đã xuất cho subset 269 cảm biến, đủ 4 metric và 12 horizon. Kết quả raw head khớp PyTorch tại origin dùng để kiểm tra parity. |
| Tọa độ | Tạo 218 ID match từ file tọa độ đã có trên máy và subset crosswalk. 51 assignment tạm thời bị loại khỏi bản đồ. Đây là kiểm tra ID, chưa xác nhận hiện trường. |
| Môi trường tích hợp | Chưa chạy PeMS live, image build, K3s, HDFS/MongoDB/Kafka thực, các bài phục hồi liên dịch vụ hoặc đo RAM toàn stack. |

## Kết quả STID offline

Holdout có 2.537 origin theo thứ tự thời gian, 269 cảm biến và đầy đủ 12 horizon. Thời gian p50 khoảng 5,25 ms và p95 khoảng 6,04 ms, gồm feature extraction và inference NumPy trong tiến trình local với một thread. Số liệu phản ánh model trên PEMS04 lịch sử.

| Metric | MAE +5 phút | MAE +60 phút |
|---|---:|---:|
| Flow (xe/5 phút) | 20,55 | 28,12 |
| Speed (mph) | 1,12 | 2,31 |
| Occupancy (tỷ lệ) | 0,0078 | 0,0115 |
| Density ước tính (xe/dặm) | 4,71 | 7,74 |

Báo cáo đầy đủ được tạo cục bộ tại `artifacts/d04_269/option4/evaluation.json`. File này thuộc thư mục artifact local. Dùng script chuẩn bị model trong runbook để tái tạo trên máy khác.

Để ghi nhận giới hạn dưới 9 GB, cần chạy K3s trên máy demo và đo các chế độ live hoặc replay, batch và restart theo kế hoạch. Topology nút giao D04 đã xác minh là đầu vào bắt buộc để bật bảo toàn luồng trên dữ liệu thật. [Runbook](../k8s/option4/README.md)

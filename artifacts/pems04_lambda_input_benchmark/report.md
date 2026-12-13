# PEMS04 Lambda-input forecasting benchmark

PEMS04 has 16,992 five-minute ticks and 307 sensors. Training uses the same first 70% split and sampled 500 training origins as the repository Lambda Ridge pipeline. Test uses every valid five-minute origin in the final 15% (2,537 origins); the middle 15% remains validation and is not used for fitting.

All methods use the same `feature_matrix()` contract as `StatefulForecaster`: 26 features computed from a contiguous 13-tick window ending at the current tick. The target is future density (`12 × flow / speed`) at 15, 30 and 60 minutes. Test origins are replayed in order; observations from earlier test ticks are available to later origins, as in a live stream. No feature uses a future tick.

STID-lite is a shared MLP over those 26 features plus an 8-dimensional learned sensor embedding inferred from stable sensor row order. LightGBM uses the same 26 values plus sensor ID as a categorical model input. The Ridge row is the current pipeline estimator retrained with its existing StandardScaler + Ridge settings.

## Performance

MAE/RMSE are in vehicles per mile. Lower MAE/RMSE/WAPE and higher R² are better.

| Horizon | Method | MAE | RMSE | WAPE | Pooled R² | Test samples |
|---:|---|---:|---:|---:|---:|---:|
| 15 min | Current Lambda Ridge | 5.747 | 11.728 | 12.34% | 0.9258 | 778,859 |
| 15 min | STID-lite (Lambda features) | 5.856 | 11.735 | 12.58% | 0.9257 | 778,859 |
| 15 min | LightGBM (Lambda features) | 5.842 | 13.170 | 12.55% | 0.9064 | 778,859 |
| 15 min | Persistence | 6.270 | 12.874 | 13.47% | 0.9106 | 778,859 |
| 30 min | Current Lambda Ridge | 7.416 | 15.591 | 15.93% | 0.8688 | 778,859 |
| 30 min | STID-lite (Lambda features) | 7.215 | 15.287 | 15.49% | 0.8739 | 778,859 |
| 30 min | LightGBM (Lambda features) | 7.060 | 16.298 | 15.16% | 0.8566 | 778,859 |
| 30 min | Persistence | 8.203 | 17.289 | 17.62% | 0.8386 | 778,859 |
| 60 min | Current Lambda Ridge | 10.185 | 20.368 | 21.87% | 0.7760 | 778,859 |
| 60 min | STID-lite (Lambda features) | 9.560 | 19.732 | 20.53% | 0.7898 | 778,859 |
| 60 min | LightGBM (Lambda features) | 8.950 | 20.772 | 19.22% | 0.7670 | 778,859 |
| 60 min | Persistence | 11.947 | 23.866 | 25.65% | 0.6925 | 778,859 |

## Kết quả và khuyến nghị cho pipeline

- **15 phút:** MAE thấp nhất là Current Lambda Ridge (5.747); WAPE thấp nhất là Current Lambda Ridge (12.34%); R² cao nhất là Current Lambda Ridge (0.9258).
- **30 phút:** MAE thấp nhất là LightGBM (Lambda features) (7.060); WAPE thấp nhất là LightGBM (Lambda features) (15.16%); R² cao nhất là STID-lite (Lambda features) (0.8739).
- **60 phút:** MAE thấp nhất là LightGBM (Lambda features) (8.950); WAPE thấp nhất là LightGBM (Lambda features) (19.22%); R² cao nhất là STID-lite (Lambda features) (0.7898).

Nếu cần cân bằng cả MAE, WAPE và R², giữ Ridge hiện tại ở 15 phút và dùng STID-lite ở 30/60 phút làm candidate: trong lần chạy này STID cải thiện cả ba metric so với Ridge tại hai chân trời đó. Nếu ưu tiên MAE/WAPE, LightGBM là lựa chọn tốt hơn ở 30/60 phút, nhưng R² thấp hơn STID và Ridge.
STID-lite có p95 end-to-end 2.349 ms; LightGBM 7.702 ms, đều thấp hơn nhiều so với tick đầu vào 5 phút.
Đây là khuyến nghị cho shadow test. Chưa bật model mới trong Docker service; trước khi chuyển đổi cần xác nhận theo từng sensor/khung giờ và theo dõi p95/p99 khi có Kafka/DB.

## Thời gian huấn luyện

| Bước | Thời gian |
|---|---:|
| Dựng train feature chung (500 origin) | 0.339 s |
| Ridge | 0.515 s |
| STID-lite | 4.047 s |
| LightGBM, ba model theo horizon | 4.385 s |

## Latency

Latency covers the same online feature build and one per-tick prediction for all 307 sensors. Mean and p95 are reported; training is excluded from inference latency.

| Method | Feature build mean/p95 (ms) | Model mean/p95 (ms) | End-to-end mean/p95/max (ms) |
|---|---:|---:|---:|
| Current Lambda Ridge | 0.821 / 1.013 | 0.849 / 1.091 | 1.670 / 2.070 / 5.714 |
| STID-lite (Lambda features) | 0.821 / 1.013 | 1.041 / 1.392 | 1.862 / 2.349 / 12.054 |
| LightGBM (Lambda features) | 0.821 / 1.013 | 6.030 / 6.780 | 6.851 / 7.702 / 27.956 |

## Phạm vi và giới hạn

Metric được gộp trên mọi cảm biến và toàn bộ test origin; chưa phân rã theo từng cảm biến hoặc giờ. Mô hình được giữ cố định trong replay, không có cập nhật theo drift.

Latency gồm dựng feature và dự báo mô hình; không gồm nhận/giải mã Kafka, ghi PostgreSQL, khởi tạo container hoặc tranh chấp tài nguyên. Các số p95 dưới 5 phút cho thấy phần model có dư địa về chu kỳ tick, nhưng chưa phải SLA end-to-end của Docker stack.

Các checkpoint là artifact thử nghiệm. Feature và target khớp predictor, nhưng cần adapter để ghép ba đầu ra LightGBM hoặc gọi STID với đúng thứ tự 307 cảm biến; benchmark chưa thay model đang chạy trong Docker.

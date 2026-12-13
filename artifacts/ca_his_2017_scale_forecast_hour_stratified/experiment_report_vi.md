# Báo cáo thí nghiệm dự báo lưu lượng CA-HIS 2017

## Mục tiêu

Đánh giá Graph AR, seasonal graph linear, STID-lite, LightGBM và persistence trên CA-HIS 2017 ở các chân trời 15, 30 và 60 phút. Lần chạy này thay 64 mốc cách đều bằng mẫu phân tầng theo giờ trong ngày, để các giờ trong ngày được đại diện cân bằng hơn và các mốc nằm gần nhau hơn trong từng ngày.

## Thiết kế và tính toàn vẹn dữ liệu

- CA-HIS có 105.120 mốc cách nhau 5 phút và 8.600 ID cảm biến. Tập train là `[0, 73.584)`; tập test là `[73.584, 105.120)`, theo thứ tự thời gian.
- Có 8.146 cảm biến có quan sát trong train và được dùng đánh giá. 454 cảm biến không có nhãn train nên bị loại; không nội suy nhãn train cho các cảm biến này.
- Chọn 64 forecast origin ở 4 ngày trong test: 2017-09-26, 2017-10-24, 2017-11-20 và 2017-12-18. Mỗi ngày có 16 mốc; mỗi giờ trong ngày có 2–3 mốc trên toàn mẫu. Khoảng cách trung vị giữa origin liên tiếp là 85 phút. Các cụm ngày vẫn cách nhau tối đa khoảng 27,1 ngày để giữ một phần độ phủ thời gian của test.
- Split, thống kê chuẩn hóa, mẫu train và tương quan đồ thị đều chỉ dùng train. Mỗi dự báo chỉ dùng dữ liệu đến origin; giá trị thiếu đầu vào được điền bằng quan sát trước gần nhất. Chỉ các target vốn có quan sát mới được chấm điểm; coverage target trong test xấp xỉ 99,82%.
- Đồ thị của các phương pháp graph là tương quan lưu lượng tính từ train, không phải kết nối đường thật. CA-HIS không có tọa độ/topology đầy đủ cho toàn bộ cảm biến.

## Kết quả dự báo

MAE và RMSE tính cùng đơn vị lưu lượng của CA-HIS. WAPE thấp hơn và R² cao hơn thường tốt hơn.

| Chân trời | Phương pháp | MAE | RMSE | WAPE | R² |
|---:|---|---:|---:|---:|---:|
| 15 phút | Graph AR đệ quy | 28,856 | 43,275 | 11,57% | 0,9431 |
| 15 phút | Seasonal graph linear | 25,246 | 39,212 | 10,12% | 0,9533 |
| 15 phút | STID-lite | 28,923 | 43,351 | 11,60% | 0,9429 |
| 15 phút | **LightGBM** | **22,540** | **35,213** | **9,04%** | **0,9623** |
| 15 phút | Persistence | 25,786 | 39,768 | 10,34% | 0,9520 |
| 30 phút | Graph AR đệ quy | 37,112 | 53,708 | 14,80% | 0,9126 |
| 30 phút | Seasonal graph linear | 31,413 | 47,743 | 12,52% | 0,9309 |
| 30 phút | STID-lite | 27,862 | 41,717 | 11,11% | 0,9473 |
| 30 phút | **LightGBM** | **25,698** | **40,184** | **10,25%** | **0,9511** |
| 30 phút | Persistence | 31,420 | 48,292 | 12,53% | 0,9293 |
| 60 phút | Graph AR đệ quy | 53,820 | 74,975 | 21,15% | 0,8284 |
| 60 phút | Seasonal graph linear | 47,057 | 68,767 | 18,49% | 0,8557 |
| 60 phút | **STID-lite** | **29,948** | **44,817** | **11,77%** | **0,9387** |
| 60 phút | LightGBM | 32,115 | 49,639 | 12,62% | 0,9248 |
| 60 phút | Persistence | 47,060 | 71,162 | 18,49% | 0,8454 |

LightGBM đứng đầu ở 15 và 30 phút. STID-lite đứng đầu ở 60 phút. STID-lite kém persistence ở 15 phút trong mẫu này, nhưng tốt hơn persistence ở 30 và 60 phút. Graph AR đệ quy suy giảm rõ ở chân trời 60 phút; do đó không nên chọn làm predictor duy nhất cho cả ba chân trời chỉ dựa trên kết quả này.

## STID-lite và chi phí chạy

STID-lite dùng 12 quan sát quá khứ (1 giờ), embedding cho cảm biến, giờ trong ngày, thứ trong tuần và chân trời dự báo. Mạng MLP dùng chung cho các cảm biến, dự báo trực tiếp từng chân trời thay vì cuốn dự báo vào input kế tiếp. Mô hình fit 3 epoch trên 512 train origin, khoảng 12,3 triệu target quan sát mỗi epoch; thời gian fit đo được là 66,42 giây.

| Phương pháp | Fit/setup (giây) | Suy luận 64 origin (giây) | ms/origin |
|---|---:|---:|---:|
| Graph AR | 20,36 | 3,266 | 51,03 |
| Seasonal graph linear | 67,05 | 0,504 | 7,88 |
| STID-lite | 66,42 | 0,420 | 6,56 |
| LightGBM | 89,17 | 2,881 | 45,01 |

Trên máy benchmark, cả STID-lite và LightGBM đều có thời gian suy luận thấp hơn nhiều so với chu kỳ dữ liệu 5 phút. Ước lượng tuyến tính cho 10.000 cảm biến lần lượt khoảng 8 ms và 55 ms mỗi origin; đây là phép ngoại suy, không phải phép đo triển khai 10.000 cảm biến. Chưa đo p95/p99, độ trễ Kafka/DB, hoặc tải đồng thời.

## Đối chiếu với mẫu 64 mốc cách đều trước đó

STID-lite có MAE 30,699 → 28,923 ở 15 phút và 31,694 → 27,862 ở 30 phút; ở 60 phút, MAE đổi từ 28,442 lên 29,948. Đây là hai tập target khác nhau do cách chọn origin khác nhau, vì vậy không thể quy phần thay đổi này cho việc mô hình tốt lên hoặc kém đi. Kết quả cho thấy metric nhạy với thời điểm test và cần đánh giá trên replay dày hơn.

## Kết luận và khuyến nghị cho pipeline

**Khuyến nghị benchmark theo từng chân trời: dùng LightGBM cho 15/30 phút và STID-lite cho 60 phút làm candidate predictor.** Đây là lựa chọn có MAE/WAPE tốt nhất ở từng chân trời trong lần chạy này; cả hai đều suy luận nhanh. Nếu buộc phải giữ một mô hình cho cả ba chân trời, LightGBM có điểm tốt nhất ở hai chân trời ngắn, nhưng đánh đổi độ chính xác ở 60 phút so với STID-lite.

Chưa nên thay model production ngay bằng các artifact CA-HIS. Predictor Docker hiện tại nạp `artifacts/model.joblib`, kiểm tra schema và số cảm biến PEMS04 là 307; còn benchmark này fit riêng trên 8.146 cảm biến CA-HIS. Feature schema và embedding/ID cảm biến cũng khác. Cần fit lại trên dữ liệu đích PEMS04, đóng gói model theo contract của `StatefulForecaster`, rồi chạy shadow replay trên các mốc 5 phút thật trước khi chuyển traffic. Đặc biệt, benchmark hiện chưa đo horizon 5 phút và chỉ dùng 64 origin ở 4 ngày, chưa phải đánh giá online liên tục.

### Các bước trước khi bật trong pipeline

1. Train LightGBM và STID-lite trên cùng tập train PEMS04, cùng split thời gian và cùng feature contract.
2. Replay toàn bộ hoặc một mẫu dày của test 5 phút, báo cáo metric theo giờ, ngày thường/cuối tuần và từng cảm biến; giữ persistence làm mốc tối thiểu.
3. Chạy shadow mode: ghi dự báo của model mới song song với model hiện tại, chỉ chấm điểm khi target thực tế đến và theo dõi độ trễ p95/p99 cùng coverage.
4. Chỉ chuyển sang predictor mới khi kết quả ổn định trên nhiều khoảng thời gian và không có rò rỉ tương lai; giữ phương án quay lại model cũ.

## Tệp kết quả

- [Bảng benchmark đầy đủ](performance.csv)
- [Độ trễ](latency.csv)
- [Metadata, split và kiểm tra leakage](benchmark.json)
- [Dự báo theo từng sensor/origin](predictions.npz)
- [Báo cáo kỹ thuật gốc](report.md)

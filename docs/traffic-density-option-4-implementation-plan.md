# Kế hoạch triển khai Option 4 — ML-centric Lambda

**Trạng thái** · Bản trình duyệt sau khi chốt 10 quyết định kiến trúc. Mốc đối chiếu là `main` tại `e4ef2ec`. Mọi cấu hình và ngưỡng bên dưới là mục tiêu triển khai và nghiệm thu. Chưa có kết quả chạy stack mới.

## 1. Phạm vi đã xác nhận

| Hạng mục | Quyết định |
|---|---|
| Kiến trúc | Lambda với batch xử lý lịch sử, speed xử lý dữ liệu mới và FastAPI hợp nhất kết quả |
| Kubernetes | K3s một node trên WSL2, dùng containerd tích hợp |
| Serving | MongoDB là database phục vụ API và predictor. SQLite trong crawler giữ trạng thái tải file cục bộ |
| Lưu trữ phân tán | HDFS với 1 NameNode, 2 DataNode và replication factor 2 |
| Hàng đợi | Kafka 1 broker KRaft |
| Spark | 1 driver và 2 executor, tổng ngân sách khởi điểm 3.072 MiB |
| Ingest | Gộp crawler và Kafka producer vào một service |
| Online ML | Gộp causal cleaner và STID NumPy vào một service |
| Đầu ra | Flow, speed, occupancy và density ước tính tại 12 horizon từ +5 đến +60 phút, bước 5 phút |
| Job nặng | MLlib, GraphFrames, benchmark và compaction chạy tuần tự. Huấn luyện STID diễn ra ngoài phiên chạy live |

Hạ tầng một máy dùng để nghiệm thu Kubernetes, Spark phân tán giữa các pod và HDFS replication giữa các DataNode. Phạm vi chịu lỗi của demo là pod hoặc tiến trình.

~~~mermaid
flowchart LR
    PeMS["PeMS D04"] --> Ingest["Crawler và ingest"]
    Ingest --> Raw["Kafka raw ticks"]
    Raw --> ML["Causal cleaner và STID"]
    ML --> Clean["Kafka clean ticks"]
    Raw --> Archive["Spark archive"]
    Clean --> Archive
    Clean --> Speed["Spark window analytics"]
    Archive --> Bronze[("HDFS Bronze và Silver")]
    Bronze --> Batch["Spark batch và backfill"]
    Batch --> Gold[("HDFS Gold")]
    Gold --> Serving[("MongoDB")]
    Speed --> Serving
    ML --> Serving
    Serving --> ML
    Serving --> API["FastAPI và dashboard"]
~~~

## 2. Ngân sách RAM

**Mục tiêu khởi điểm là 8.192 MiB, tương đương 8,59 GB. Ngưỡng nghiệm thu tối đa là 9,00 GB thập phân.** Phạm vi đo gồm môi trường WSL chạy stack, Kubernetes, runtime, pod và bộ nhớ đệm của hệ điều hành khách. Windows và trình duyệt được theo dõi riêng để kiểm tra máy còn đủ RAM.

| Thành phần | Dự trù | Cấu hình và cách giảm RAM |
|---|---:|---|
| WSL2, K3s và containerd | 1.792 MiB | Một node, SQLite cho control plane, tắt Traefik và ServiceLB khi dùng port-forward. Tính cả Metrics Server, Linux và cache đĩa trong phần nền. |
| Kafka KRaft | 640 MiB | Heap khởi điểm 128–384 MiB. Nén LZ4 nếu đã kiểm chứng client, gửi theo tick, giới hạn hàng đợi và retention. |
| HDFS NameNode | 512 MiB | Heap thử nghiệm 320 MiB. Ghi Parquet theo ngày và compact các partition lịch sử đã đóng để giảm metadata. |
| HDFS DataNode ×2 | 768 MiB | 384 MiB mỗi pod, heap thử nghiệm 192 MiB. Mỗi pod có PVC riêng, ghi theo lô và kiểm tra số replica thực tế. |
| MongoDB | 640 MiB | WiredTiger cache khởi điểm 0,256 GB. Giới hạn pool kết nối và index. Dữ liệu dashboard gần đây ở MongoDB, lịch sử dài hạn ở HDFS. |
| Crawler và ingest | 192 MiB | Một runtime, đọc TXT theo dòng, giới hạn số file đang xử lý và tái sử dụng Kafka producer. |
| Cleaner và STID | 384 MiB | Lịch sử cửa sổ trượt bằng mảng float32 và mask. Nạp topology dạng sparse và model NumPy một lần, dùng 1–2 BLAS thread. Giới hạn cache theo số sensor và 28 ngày. |
| FastAPI và dashboard | 192 MiB | Một worker, pool DB nhỏ, cache metadata, phân trang và lấy đúng metric/horizon được chọn. |
| Spark driver | 1.024 MiB | 640 MiB heap + 384 MiB overhead, giới hạn kết quả trả về driver và tránh collect dữ liệu lịch sử lớn. |
| Spark executor ×2 | 2.048 MiB | 1.024 MiB mỗi pod, 640 MiB heap + 384 MiB overhead, 1 core mỗi executor. Giới hạn input theo trigger và kích thước partition. |
| **Tổng dự trù** | **8.192 MiB** | Dư địa khoảng 391 MiB tới 9,00 GB. Số liệu cần được đo lại trên máy chạy demo. |

Ngân sách trên tính cả heap và overhead. Khi nghiệm thu, đo bộ nhớ tổng của WSL và ghi riêng peak từng pod để chẩn đoán. Tránh cộng số đo WSL với các pod đã nằm trong WSL. Theo dõi swap và OOM cùng với RAM. Kiểm tra mức sử dụng khi máy mới bật cụm, khi các query lên state ổn định, lúc replay backlog, khi chạy batch và lúc khôi phục sau lỗi. [Cấu hình WSL](https://learn.microsoft.com/en-us/windows/wsl/wsl-config), [Spark memory configuration](https://spark.apache.org/docs/3.5.7/configuration.html), [WiredTiger cache](https://www.mongodb.com/docs/manual/core/wiredtiger/)

### Điều phối Spark

| Chế độ | Tác vụ và cơ chế thực thi | Điều kiện đạt |
|---|---|---|
| Live | Một Spark application chạy các query archive và analytics, mỗi query có checkpoint riêng trên HDFS. Driver và executor dùng chung giữa các query. | Dự báo qua nhiều chu kỳ 5 phút, Spark lag ổn định và bộ nhớ dưới ngưỡng. |
| Batch nhỏ | Tính seasonal baseline và cập nhật Gold theo partition. Một lượt chạy tại một thời điểm, dùng chung SparkContext và hai executor của ứng dụng live. Scheduler đặt batch vào pool ưu tiên thấp, giới hạn lượng input và thời gian chạy. | Luồng dự báo vẫn phát đúng nhịp, kết quả batch xuất bản đủ và Spark theo kịp luồng live. |
| Batch hoặc benchmark nặng | Dừng ứng dụng Spark live một cách có kiểm soát, giữ checkpoint. Đợi tài nguyên Spark được giải phóng rồi chạy đúng một ứng dụng batch với hai executor. Crawler, Kafka, cleaner, STID và API tiếp tục hoạt động. Khởi động lại Spark live sau khi batch kết thúc. | Dự báo vẫn phục vụ. Dashboard báo độ trễ cho dữ liệu Spark trong thời gian tạm dừng. Sau resume, archive và analytics đọc bù backlog từ checkpoint rồi trở về nhịp ổn định. |

Một Kubernetes CronJob tính lịch và gửi yêu cầu batch nhỏ cho driver hiện hữu. Cơ chế điều phối cấp một quyền sở hữu Spark cho chế độ live hoặc batch nặng, đợi pod driver/executor cũ đã giải phóng trước khi chuyển. Mỗi batch có deadline và có thể chạy lại bằng cùng run ID. Thời gian tạm dừng Spark phải nằm trong retention Kafka đã xác nhận và phải có đủ đĩa để chứa backlog. Với PySpark UDF, MLlib và GraphFrames, đo overhead trước khi chốt heap. Khi cần, giảm kích thước partition hoặc workload và chạy lại nghiệm thu. [Spark scheduling](https://spark.apache.org/docs/3.5.7/job-scheduling.html), [Spark trên Kubernetes](https://spark.apache.org/docs/3.5.7/running-on-kubernetes.html)

## 3. Hợp đồng dữ liệu và tốc độ xử lý

- **Kafka envelope.** Một tin nhắn cho một tick của D04. Khóa theo `source + district` ổn định trong topic live. Mỗi envelope có phiên bản schema, timestamp đo, thời điểm nhận, định danh file, checksum, revision và mảng quan sát. Producer ghi trạng thái thành công sau khi broker xác nhận. Tách topic, checkpoint và namespace lưu trữ của live với replay.
- **Định danh.** Dữ liệu D04 dùng PeMS station ID. PEMS04 lịch sử dùng ID của tensor trong namespace riêng. Giữ `model_sensor_id` và `source_sensor_id` trong crosswalk có phiên bản. Kiểm tra hash crosswalk và thứ tự 269 trạm khi load checkpoint. Gắn cờ 51 mapping tạm thời trong dữ liệu và báo cáo kết quả.
- **Đơn vị.** Flow là số xe trong 5 phút, speed là mph, occupancy chuẩn hóa thành tỷ lệ 0–1 sau khi xác minh nguồn. Density ước tính bằng `12 × flow / speed` khi giá trị hợp lệ và speed dương. Giá trị 0 quan sát hợp lệ vẫn được giữ khi chuẩn hóa.
- **Thời gian.** Lưu UTC cho event time, thời điểm ingest, thời điểm sẵn sàng và thời điểm tạo forecast. Tính lịch theo `America/Los_Angeles`, với quy ước weekday thống nhất từ thứ Hai bằng 0. Mốc DST không giải được qua thông tin nguồn được đưa vào quarantine. Dùng cùng ranh giới `[start, end)`, window size và slide cho aggregate batch/speed.
- **Raw và clean.** Raw giữ giá trị gốc, null, source và revision. Quarantine giữ payload/schema lỗi kèm lý do. Clean bổ sung mask quan sát, cờ impute theo từng metric, phương pháp, phiên bản topology/cleaner và thời điểm quyết định. Spark `explode` mảng để phân tích theo sensor. STID đọc tensor đúng thứ tự model.
- **Dữ liệu đến muộn.** Dùng checksum và định danh file để phát hiện bản mới hoặc bản sửa. Bản đo đến trễ vẫn được archive để batch xử lý. Speed layer dùng 15 phút làm watermark khởi điểm và hiệu chỉnh theo số đo. Kiểm tra timestamp quá xa tương lai trước khi tính watermark.
- **Chống đếm trùng.** Theo dõi cả Kafka offset và khóa nghiệp vụ. Spark chuẩn hóa và dedup trước cộng gộp. Dùng một query dedup Append ghi Silver trung gian, sau đó query cửa sổ Update đọc Silver với checkpoint riêng. Kiểm thử thứ tự/độ trễ khi chuyển qua Silver và chọn watermark từng query theo fixture và số đo. Revision xung đột sau khi đã publish được sửa qua batch bằng quy tắc revision xác định.
- **Điều kiện xuất bản dự báo.** Predictor dùng bản ghi có event time phù hợp với origin và đã sẵn sàng tại lúc ra quyết định. Dự báo phát ngay khi tick đủ điều kiện, không chờ Spark watermark. Backfill lưu revision của dữ liệu đo và kết quả đánh giá, giữ dự báo đã phát hành để đo đúng chất lượng online.

Spark 3.5 giới hạn việc ghép nhiều toán tử có state trong một số output mode. Tách checkpoint và kiểm thử cả luồng qua Silver giúp kiểm soát giới hạn này. [Structured Streaming](https://spark.apache.org/docs/3.5.7/structured-streaming-programming-guide.html), [Spark Kafka source](https://spark.apache.org/docs/3.5.7/structured-streaming-kafka-integration.html)

## 4. Cleaner, predictor và phân tích

### 4.1. Causal cleaner

Sửa parser để phát tick có trạm thiếu hoặc mẫu đo lỗi theo từng metric, đồng thời giữ giá trị gốc và lý do. Kiểm tra định danh bắt buộc trước khi publish. Service ML giữ tối đa 28 ngày lịch sử trong bộ đệm vòng và tới 13 tick cho STID. Lịch sử cleaner được khôi phục từ snapshot có phiên bản và dữ liệu đã lưu với cutoff rõ ràng.

| Metric | Thiết kế |
|---|---|
| Flow | Dùng Multi-node Flow Balance cho junction nhập/tách đã xác minh. Dùng các lag trước tick từ 1 đến 6, tối đa 8 cảm biến nguồn và hiệu chỉnh cửa sổ trượt. Ưu tiên thống kê gia tăng khi công thức cho phép. |
| Speed và occupancy | Thử dự đoán từ quan sát quá khứ của sensor và láng giềng hợp lệ. So với persistence và seasonal median trên cùng holdout trước khi bật. |
| Fallback | Dùng seasonal hoặc giá trị gần nhất còn trong giới hạn tuổi. Nếu không đủ đầu vào đáng tin, đánh dấu thiếu và hiển thị forecast chưa sẵn sàng cho tick đó. |

`distance.csv` phục vụ láng giềng. Để bật bảo toàn luồng cần kiểm tra trạm theo hướng tuyến, các nhánh vào/ra, coverage và phần lưu lượng không quan sát được. Nếu chưa có topology thật đủ điều kiện, chạy nghiệm thu trên junction fixture và báo coverage live của fallback. Giá trị impute được loại khỏi ground truth của benchmark.

### 4.2. STID trên CPU

Giữ checkpoint v1 cho đường cũ. Mở rộng bundle NumPy theo phiên bản mới để phục vụ đủ 12 horizon và 4 metric. STID hiện đã có raw head cho ba metric tại 12 horizon. Exporter và density head/blend hiện phục vụ 3 horizon, vì vậy cần fit và kiểm chứng lại head/blend cho đủ 12 horizon trước khi publish bundle mới. Giữ cùng input 13 tick × 269 sensor × 3 metric cho model hiện tại.

Kiểm tra parity với PyTorch theo từng metric và horizon. Dùng split theo thời gian, thống kê fit trên train và dùng validation để chọn mô hình. Báo MAE, RMSE, WAPE, R², coverage và độ trễ p50/p95 theo metric và horizon. Tách kết quả 218 mapping có bằng chứng tốt hơn và 51 mapping tạm thời. Ghi kết quả WAPE/R² không xác định khi mẫu số hoặc phương sai ground truth không đủ. PEMS04 dùng để benchmark có kiểm soát. Đánh giá live cần quan sát D04 độc lập và replay theo thứ tự dữ liệu thực sự đến.

### 4.3. Spark analytics và rubric

| Hạng mục | Tác vụ minh họa và bằng chứng |
|---|---|
| Window, pivot/unpivot, custom aggregation | Rolling 15/30/60 phút, heatmap theo giờ/ngày, grouped Pandas UDF tính congestion score trên nhóm có kích thước giới hạn. Fixture kiểm tra giá trị và đối chiếu với biểu thức native. |
| Transformations và UDF | Chuỗi parse, validate, chuẩn hóa, tính density, tạo quality flag và lag đúng timestamp. UDF phân loại chất lượng trên batch. |
| Joins | Broadcast metadata, sort-merge forecast với actual trên lịch sử đủ lớn, multi-join graph và metadata để tạo neighbor features. Lưu physical plan và kiểm tra cardinality. |
| Tối ưu | Parquet theo ngày để pruning. Dùng catalog table hữu hạn cho benchmark bucketing. Cache khi có reuse và unpersist sau job. So sánh input bytes, shuffle, spill, RAM đỉnh và thời gian với kết quả nghiệp vụ bằng nhau. |
| Structured Streaming | Dùng Update cho số liệu tạm thời. Demo Append cho cửa sổ đã chốt và Complete trên fixture nhỏ. Kiểm tra watermark, state, duplicate, backlog và restart. |
| MLlib, GraphFrames, thống kê | MLlib LinearRegression L2 làm đối chứng trên cùng target/horizon. GraphFrames tính connected components trên snapshot cảm biến ùn tắc với cạnh hợp lệ. Anomaly và drift dùng baseline đã publish kèm coverage. |

## 5. Batch, MongoDB và dashboard

HDFS Bronze chứa Kafka envelope và dữ liệu lỗi để audit. Crawler giữ TXT gốc theo checksum trên PVC và chuyển phần cần lưu dài hạn lên HDFS theo lô, với manifest và xác nhận checksum trước khi dọn staging. Silver chứa quan sát chuẩn hóa, provenance và dữ liệu làm sạch. Gold chứa cửa sổ đã xác nhận, baseline, feature, cụm ùn tắc và metrics. Compaction xuất partition mới, xác nhận nội dung rồi mới thay manifest để tránh mất file mà checkpoint còn tham chiếu.

Batch chạy trên lịch sử cùng nguồn. Seasonal baseline dùng phiên bản bất biến, số mẫu, cutoff và fallback từ slot theo thứ sang nhóm ngày hoặc giờ khi dữ liệu còn ít. Cửa sổ batch và speed dùng cùng khóa và cùng đơn vị. API ưu tiên batch khi coverage đủ, dùng speed khi dữ liệu còn tạm thời và hiển thị trạng thái thiếu nếu cả hai chưa có. Baseline kỳ vọng có trường riêng với quan sát thực tế. Backfill chạy theo ngày hoặc khoảng thiếu, xuất revision mới và giữ khóa nghiệp vụ ổn định.

MongoDB cung cấp các collection cho `observations`, `forecasts`, `traffic_windows`, `baselines`, `anomalies`, `model_metrics` và trạng thái công bố. Mỗi document forecast theo sensor, origin và model version chứa 12 horizon. Dùng unique key, bulk upsert giá trị tuyệt đối và commit marker cho tick hoàn tất. Khi restart, predictor chỉ dùng tick đã công bố đầy đủ. Bản backfill và dữ liệu đến muộn cập nhật lịch sử và scoring qua revision riêng. Retry được kiểm tra bằng đối chiếu số bản ghi và giá trị với lần chạy chuẩn.

FastAPI chuyển đường đọc live sang MongoDB, dùng pool kết nối nhỏ và truy vấn theo khoảng/horizon. Dashboard hiện timestamp nguồn, thời gian cập nhật, metric, horizon, giá trị đo, giá trị impute, forecast, baseline, độ mới của kết quả Spark và trạng thái mapping. Chỉ vẽ điểm có tọa độ đã đối chiếu. Dữ liệu được đánh giá khi actual đã đến và đủ điều kiện. HDFS và MongoDB có cơ chế xuất bản riêng. Nghiệm thu hiệu ứng ghi một lần theo khóa nghiệp vụ trong các kịch bản thử lỗi cụ thể.

## 6. Trình tự triển khai và điều kiện chuyển bước

| Bước | Công việc | Điều kiện chuyển bước |
|---|---|---|
| 0. Chuẩn bị | Kiểm tra WSL2, headroom của Windows, phiên bản K3s và image Spark 3.5.9/Scala 2.12 trong repo. Ghim connector và GraphFrames sau smoke test. Tái tạo subset 269, đồng bộ graph, model, crosswalk và tọa độ. Kiểm tra PeMS D04 và chuẩn bị replay xác định. | Ghi hash input/artifact và đo RAM nền. Có dữ liệu replay đủ 13 tick. Xác nhận trạng thái dữ liệu live, tọa độ và topology trước khi cam kết coverage. |
| 1. Hạ tầng | Triển khai K3s, Kafka, HDFS và MongoDB. Dùng namespace riêng, quyền driver giới hạn, Secret và PVC riêng. Kiểm tra đường mạng từ driver/executor tới các sink. | Kafka round-trip, HDFS có 2 DataNode và 2 replica, MongoDB upsert và đọc lại qua API. Có số đo RAM khi idle. |
| 2. Luồng live | Gộp crawler/ingest, ghi raw Kafka, Spark đọc trực tiếp. Đưa cleaner, bundle STID mới và MongoDB adapter vào luồng. Tích hợp map và kiểm tra replay/live. | Tick đủ và tick thiếu đều có hành vi xác định. Forecast đúng 12 horizon × 4 metric khi đủ input. Hai executor thực thi task và có số đo RAM thực tế. |
| 3. Batch Lambda | Xây dựng Bronze/Silver/Gold, điều phối baseline, compaction và backfill. Cập nhật API reconciliation. | Hai phiên bản baseline xuất bản đúng, late correction đi từ archive đến Gold, backfill chạy hai lần cho cùng kết quả nghiệp vụ. |
| 4. Spark nâng cao | Hoàn thiện phép biến đổi, join, benchmark tối ưu, MLlib, GraphFrames, anomaly/drift và demo output modes. | Mỗi kỹ thuật có fixture, output và bằng chứng Spark tương ứng. Job nặng chạy tuần tự theo ngân sách. |
| 5. Nghiệm thu | Chạy đo live, batch và phục hồi. Chạy thử hỏng pod hoặc sink trong môi trường nghiệm thu, lưu dashboard và runbook. | Đạt ngưỡng RAM và độ trễ, bảng rubric có bằng chứng theo commit. |

**Đầu vào cần xử lý ở bước 0.** Checkout hiện có crosswalk 269 và checkpoint STID gốc. Các đường dẫn cấu hình cho bundle STID 269, graph subset, tọa độ và thư mục crawl D04 chưa có tại thời điểm rà soát. Khôi phục hoặc tạo lại đúng phiên bản trước khi nghiệm thu live. Xác minh topology riêng cho phần bảo toàn luồng. [Hướng dẫn repo](../README.md), [Quy trình tạo subset 269](d04-269-subset-model.md), [Cleaner hiện có](../src/traffic_density/cleaning.py), [Exporter hiện có](../scripts/export_stid_hybrid.py)

**Cutover.** Chạy replay với stack và topic riêng, sau đó chạy shadow bằng bản sao dữ liệu đầu vào. Chuyển API/dashboard sau khi đối chiếu kết quả, budget và tính ổn định. Giữ dữ liệu, volume và cấu hình phục hồi của PostgreSQL trong giai đoạn chuyển đổi. Khi đo Option 4, chạy riêng stack Option 4 để số đo phản ánh đúng ngân sách đã chốt.

## 7. Nghiệm thu và bằng chứng

| Kiểm tra | Điều kiện đạt |
|---|---|
| HDFS và Kubernetes | HDFS read/write từ Spark, 2 replica và đọc đúng checksum khi dừng một DataNode trong thử nghiệm. Kubernetes có bằng chứng cả 2 executor thực thi task. Pod và dữ liệu phục hồi trên môi trường một máy. |
| Pipeline end-to-end | Replay có thể lặp lại, sau đó tick PeMS thực đi từ crawler trong K3s tới dashboard. Live và replay có source riêng. MongoDB là nguồn đọc của các endpoint live được demo. |
| Chất lượng và leakage | Fixture có null, zero, missing slot, duplicate, tập dữ liệu đến trễ hoặc bị sửa. Kết quả dùng đúng event time và availability cutoff. Forecast đã phát hành giữ nguyên qua backfill. Topology thật và fixture được ghi rõ khi báo kết quả. |
| Phục hồi Spark và MongoDB | Thử restart driver/executor và lỗi sink trước hoặc sau khi ghi. So với lần chạy chuẩn về coverage, khóa, aggregate count và giá trị, kể cả duplicate có offset khác. Kiểm tra lag giảm về mức bình thường khi đọc bù. |
| Lambda và kỹ thuật Spark | Cửa sổ chỉ batch, chỉ speed, chồng lấn và có gap đều có trạng thái đúng. Lưu plan, benchmark, window progress, GraphFrames và metrics MLlib/STID. |
| RAM và độ trễ | Peak dưới 9,00 GB cho luồng live, live cùng batch nhỏ và batch nặng theo chế độ luân phiên. Theo dõi tối thiểu 60 phút sau warm-up cho phiên live, gồm ít nhất một batch nhỏ và một lần replay backlog có ghi kích thước. Thực hiện thêm lượt chuyển chế độ và restart để đo peak. Không có OOM hoặc swap tăng kéo dài. Mục tiêu demo là p95 từ lúc tick vào Kafka tới lúc forecast sẵn sàng dưới 60 giây và xử lý xong trước tick tiếp theo. Báo riêng độ trễ từ lúc PeMS đo tới lúc crawl. |

Lưu hồ sơ theo commit SHA, phiên bản image, phiên cấu hình, run ID, nguồn dữ liệu và hash fixture trong `docs/evidence/`. Bảng nghiệm thu ghi PASS, FAIL hoặc BLOCKED theo kết quả thực. Ưu tiên hoàn thành luồng D04, khôi phục dữ liệu và ngân sách RAM trước khi tăng độ phức tạp của benchmark. Nếu 8–9 GB chưa đạt, kết quả cần chỉ rõ chế độ vượt ngưỡng, pod gây đỉnh và hành động đã thử để hạ RAM.

**Phạm vi phê duyệt lần cuối** gồm lịch dùng chung Spark cho batch nhỏ, luân phiên ứng dụng Spark cho job nặng, cutover sang MongoDB, chính sách fallback khi thiếu dữ liệu và các điều kiện nghiệm thu ở trên.


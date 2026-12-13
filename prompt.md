# Prompt triển khai trên máy sạch

Bạn đang làm việc trên một máy mới, có thể chưa có file dữ liệu, tọa độ, topology, model hoặc artifact từ máy phát triển trước. Hãy tự kiểm tra và chuẩn bị các tài nguyên cần thiết trước khi triển khai; không giả định các file local của máy khác có mặt.

# Repo và checkpoint

Repo: https://github.com/Theguywhovanish/Traffic-Density-Prediction

Checkpoint dự kiến: branch `Kubernetes_deploy` (chữ K hoa theo remote ref hiện đã thấy). Trước khi clone hoặc checkout:
1. Chạy `git ls-remote --heads` để xác minh tên branch thực tế và đúng chữ hoa/thường.
2. Nếu branch `kubernetes_deploy` viết thường tồn tại riêng, báo rõ hai branch và dùng đúng branch được yêu cầu.
3. Không tự đổi sang `main` hoặc branch gần giống nếu branch checkpoint không tồn tại.
4. Giữ nguyên thay đổi local nếu repo đã có sẵn; không reset hoặc xóa file người dùng.

Trên Windows PowerShell, nếu cần clone mới:

```powershell
git clone --branch Kubernetes_deploy --single-branch `
  https://github.com/Theguywhovanish/Traffic-Density-Prediction.git
cd Traffic-Density-Prediction
```

Nếu branch không clone được, kiểm tra lại branch bằng `git ls-remote --heads`; báo lỗi truy cập hoặc sai tên branch trước khi tự chọn branch khác.

# Chuẩn bị môi trường trên máy sạch

Kiểm tra các file đầu vào trước khi cài/chạy:

- `data/raw/pems04.npz`: dữ liệu PEMS04, dự kiến key `data`, shape `[time, sensor, 3]`, thứ tự kênh `[flow, occupancy, speed]`.
- `data/raw/distance.csv`: graph PEMS04, cần các cột `from,to,cost`.
- Không giả định `artifacts/` đã có model. Artifact benchmark/model từ máy khác có thể không được Git theo dõi; phải train lại hoặc tạo lại.
- Không giả định `data/geo/` đã có tọa độ, OSM, graph topology hoặc crosswalk. Kiểm tra các file bằng `Test-Path`/`Path.exists()` và tạo bước chuẩn bị có lỗi hướng dẫn rõ ràng nếu thiếu.

Tạo môi trường Python từ repo root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip install -r requirements-stid.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-map.txt
```

Tạo `requirements-stid.txt` chỉ chứa dependency cần cho STID/benchmark, không bắt buộc cài LightGBM. Cài PyTorch CPU phù hợp với Windows/Linux; không yêu cầu GPU. Chỉ cài thêm `requirements-streamlit.txt` nếu dashboard hiện tại cần Streamlit. Với Docker, đọc `docker-compose.yml`, `Dockerfile` và `requirements-stack.txt`, cập nhật dependency STID rồi build lại image bằng Compose; không dựa vào container/image từ máy cũ.

Tạo script kiểm tra dữ liệu trước khi benchmark. Script cần xác nhận:

- NPZ đọc được, có đúng key và ba kênh.
- Có 307 cảm biến, timestamp 5 phút liên tục, không có NaN/Inf bất ngờ.
- Flow không âm, occupancy nằm trong `[0,1]`, speed dương khi dùng tính density.
- File graph chỉ tham chiếu sensor ID hợp lệ.
- In đường dẫn tuyệt đối, shape, min/max và lỗi cụ thể nếu đầu vào thiếu hoặc sai.

# Tọa độ và bản đồ: tài nguyên có thể phải tải/tạo lại

Không hard-code đường dẫn của máy gốc như `C:\Users\LENOVO\Downloads\coordinates_PEMS04.csv`. File đó không nằm trong repo Git. Tìm tọa độ theo thứ tự:

1. Tìm file tọa độ/crosswalk đã được người dùng cung cấp trong repo hoặc qua input path.
2. Nếu không có, yêu cầu người dùng đưa file tọa độ chính xác hoặc tạo hướng dẫn lấy lại dữ liệu LargeST.
3. Theo hướng dẫn trong repo, LargeST có thể lấy từ Hugging Face:
   `https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets/tree/main/large_st`
   Cần `sensors.zip` và `2018/data.h5`; HDF5 khoảng 1,2 GB. Không tự tải nếu thiếu dung lượng, quyền truy cập hoặc xác nhận license cần thiết.
4. Dùng script map hiện có nếu branch có; nếu thiếu thì tạo script chuẩn bị dữ liệu, không giả định các script/artifact untracked ở máy phát triển cũ sẽ có trên branch.
5. Nếu cần OSM topology, kiểm tra cache trước. Khi cache không có, có thể cần internet để lấy highway geometry từ Overpass. Báo rõ cách chạy offline/online và nguồn attribution.

Tọa độ/crosswalk suy ra từ LargeST thuộc điều kiện license **CC BY-NC 4.0**; OSM thuộc **ODbL**. Giữ attribution và ghi giới hạn sử dụng trong tài liệu.

PEMS04 tensor có sensor index nhưng không nhất thiết có PeMS station ID gốc. Không ghép coordinate theo thứ tự dòng hoặc theo nearest sensor một cách mù quáng. Crosswalk phải dựa trên ID được xác minh hoặc phương pháp matching có confidence/kiểm tra duy nhất.

Trên máy hiện tại chỉ có 266 node được matching duy nhất trong benchmark geo; không được tuyên bố đã map đủ 307 node nếu chưa có nguồn tọa độ/crosswalk hợp lệ cho các node còn lại. Nếu không tìm được tọa độ đáng tin cậy cho đủ 307:
- hiển thị các node đã xác minh;
- ghi rõ danh sách và số node chưa map;
- không đoán hoặc bịa latitude/longitude;
- hoàn tất các phần code/benchmark khác và nêu chính xác file người dùng cần cung cấp để mở khóa map đầy đủ.

# A. Cleaner flow bằng bảo toàn luồng đa node

Tạo module cleaner riêng theo kiến trúc branch. Cleaner này phục vụ dữ liệu PEMS04 streaming; benchmark mặc định phải tự tạo mask từ giá trị thật trong PEMS04 nên không phụ thuộc CA-HIS HDF5 hoặc artifact từ máy khác.

Yêu cầu:

- Impute `flow` bị thiếu; giữ nguyên mọi quan sát thật, kể cả flow bằng 0.
- Phân biệt missing với zero bằng mask/`null`, không dùng NaN trong JSON.
- Tại tick `t`, chỉ dùng các quan sát đến `t`; không đọc bất kỳ tick tương lai nào.
- Nếu nhiều node cùng thiếu trong một tick, giải đồng thời trên graph thay vì điền lần lượt như thể node trước đã quan sát.
- Dùng graph có hướng và junction đã xác minh:
  - merge: tổng các luồng vào xấp xỉ luồng ra;
  - split: phân bổ luồng theo tỷ lệ nhánh ước lượng chỉ từ dữ liệu quá khứ;
  - không áp đặt bảo toàn cứng khi có ramp/đầu vào/đầu ra không được cảm biến quan sát.
- Tạo prior từ lịch sử trước đó. Có thể dùng constrained least squares/NNLS hoặc solver tương đương, có điều kiện flow không âm và regularization để tránh nghiệm không ổn định.
- Chỉ fit lane share, trọng số, residual hoặc tham số graph trên tập train/rolling history trước tick đang impute.
- Nếu hệ phương trình không đủ thông tin hoặc không hội tụ, dùng fallback causal có giới hạn tuổi dữ liệu, gắn cờ fallback và báo coverage.
- Bảo toàn flow chỉ suy ra flow; không tuyên bố nó impute được speed/occupancy. Với hai kênh đó phải có policy causal riêng hoặc giữ missing và không tạo density từ giá trị không hợp lệ.
- Lưu lại cho mỗi imputation: sensor ID, tick, giá trị điền, method, node nguồn, phương trình/junction liên quan, tuổi của prior và có dùng fallback hay không.

Benchmark cleaner trên các dạng mask ít nhất gồm:

- missing pointwise;
- missing interval;
- nhiều node liền kề cùng thiếu;
- thiếu ở split/merge;
- thiếu khi thiếu một nhánh vào/ra.

So sánh với persistence/last-value và baseline láng giềng. Báo MAE, RMSE, WAPE, normalized MAE, coverage, fallback rate và latency theo từng tình huống/khung giờ. Chỉ tính metric tại giá trị đã mask; tuyệt đối không đưa ground truth vào thuật toán.

# B. STID-lite predictor cho ba kênh và 12 chân trời

Đầu ra cần dự báo 36 target:

- `flow`, `occupancy`, `speed`;
- ở mọi bội số 5 phút từ +5 đến +60 phút: `5, 10, 15, ..., 60` (12 chân trời).

Dùng đúng feature pipeline trong branch; nếu tồn tại, kiểm tra `feature_matrix()` và `StatefulForecaster` trước khi sửa. Input online phải chỉ chứa dữ liệu đến tick hiện tại. Không tự thêm feature từ tương lai. Không dùng LightGBM trong predictor này.

Yêu cầu:

- Train đúng các target tương lai raw từ PEMS04; density có thể được dùng trong feature quá khứ nhưng không thay thế ba target này.
- Dùng một STID-lite dùng chung cho các sensor và chân trời: feature vector Lambda hiện có (nếu contract branch vẫn như hiện tại), embedding sensor ID, embedding horizon (12 mức), embedding lịch target time-of-day/weekday biết trước, shared MLP/head dự báo trực tiếp ba giá trị mỗi sensor-horizon.
- Mỗi mẫu train là `(sensor, origin, horizon)`; cùng input tại origin được kết hợp với horizon/calendar embedding tương ứng. Dự báo trực tiếp, không feed dự báo của chân trời trước vào chân trời sau.
- Output adapter phải trả tensor có shape và thứ tự cố định, ví dụ `[sensor, horizon(5..60 step 5), channel(flow, occupancy, speed)]`, tổng cộng 36 output mỗi sensor. Ghi thứ tự này vào metadata và kiểm tra khi load model.
- Dùng sensor ID ổn định theo thứ tự 307 node; fail rõ ràng nếu model và event stream không cùng sensor order.
- Dùng split thời gian sạch. Train/validation không được lẫn target qua ranh giới; test chạy theo thứ tự thời gian trên mọi tick hợp lệ hoặc nêu rõ sampling.
- Dùng PEMS04, graph, và feature contract được xác minh từ branch. Nếu dùng sensor category/ID, ràng buộc ID với thứ tự 307 node và kiểm tra metadata khi load model.
- Chuẩn hóa input/target chỉ fit trên train. Tạo train sample sao cho mọi target horizon vẫn nằm trong train split; tránh dùng target validation/test khi fit scaler hoặc embedding.
- Giữ validation 15% riêng để chọn epoch/hyperparameter/early stopping; test 15% chỉ dùng báo cáo cuối. Train origins phải đủ lịch sử và đủ 12 horizon.
- Lưu `state_dict`, scaler, embedding sizes, feature names, 12 horizons, channel order, sensor order, split, seed, epochs và cấu hình vào metadata.
- Giới hạn output theo contract: flow `≥ 0`, occupancy trong `[0,1]`, speed `> 0`.
- Không ghi đè model density đang chạy. Thêm adapter/version/config riêng; chỉ chuyển serving model nếu user yêu cầu và có migration/backward compatibility.
- Nếu giữ dashboard density, tính density dự báo từ flow/speed theo công thức và đơn vị đúng; không xóa endpoint/cột cũ một cách âm thầm.
- Cập nhật database/API để lưu giá trị forecast và absolute error cho từng metric/horizon. Chỉ tính lỗi khi quan sát thật tại target tick đã đến; lỗi không có target phải để null/pending.
- Train/benchmark cần hoạt động trên clone sạch, không phụ thuộc artifacts từ máy khác. Tạo checkpoint/report bằng script. Kết quả STID trước đó ở 15/30/60 phút chỉ là tham chiếu cục bộ; phải chạy lại cho đủ 12 chân trời trên branch/data hiện tại.
- Báo MAE, RMSE, WAPE, R² cho từng tổ hợp 3 metric × 12 horizon, cùng latency mean/p95 khi phát cả 36 output cho đủ 307 node. Tách thời gian dựng feature/model inference khỏi Kafka, DB, model load và cold start. Ghi báo cáo CSV/JSON/Markdown.

# C. Tích hợp cleaner/predictor vào stream

Đọc luồng hiện tại trước khi sửa: producer, Kafka event contract, bridge, predictor, storage, API và Docker Compose.

- Mở rộng event contract để biểu diễn field missing bằng `null`/mask nhưng vẫn kiểm tra sensor ID, timestamp, duplicate và channel bounds.
- Cleaner chạy trước bước tạo feature; bảo đảm không dùng tương lai và ghi provenance.
- Nếu dữ liệu được gửi theo từng sensor thay vì một tick đầy đủ, gom theo tick hoặc đặt deadline rõ ràng; không đọc tick tiếp theo để hoàn tất tick hiện tại.
- Predictor nhận input đã clean, dùng đúng thứ tự sensor và trả đủ 36 output (12 horizon × 3 metric).
- DB migration phải có thể chạy lại an toàn; giữ backward compatibility với dữ liệu/endpoint density đang có.
- Xử lý restart/replay giống pipeline hiện tại: seed history từ observations đã commit, không làm sai thứ tự timestamp, không tạo forecast trùng lặp.
- Thêm health/status rõ ràng nếu thiếu model, coordinate, topology hoặc dữ liệu history.

# D. Bản đồ realtime trên dashboard hiện có

Mở rộng dashboard thật đang được Docker/API sử dụng, không tạo một trang tách rời chỉ hoạt động local.

- Dùng tọa độ được xác minh và join chính xác theo sensor ID.
- Hiển thị các node trên basemap tại đúng tọa độ. Sensor trùng tọa độ phải stack/cluster; không jitter tọa độ.
- Cho chọn metric `flow`, `occupancy`, `speed` và horizon ở mọi bội số 5 phút từ 5 đến 60.
- Marker color/legend phải theo đúng đơn vị, có popup sensor ID, tọa độ, quan sát mới nhất, forecast, target time và trạng thái missing/imputed/fallback.
- Bản đồ cập nhật theo tick mới qua API hiện có; dùng polling/SSE/WebSocket phù hợp, có timestamp và báo stale khi không có cập nhật.
- Chỉ vẽ road edges đã được xác minh. Không gọi cạnh tương quan flow là tuyến đường.
- Có bảng thống kê số node: tổng 307, map được, trùng coordinate, thiếu coordinate và không có telemetry.
- Ghi attribution LargeST/OSM và license vào tài liệu/map footer khi dùng các dữ liệu đó.

# E. Tạo hướng dẫn chuẩn bị máy mới

Tạo hoặc cập nhật hướng dẫn/script first-run để dev mới biết:

1. clone đúng branch;
2. cài `.venv` và dependencies;
3. kiểm tra PEMS04 raw data;
4. tải LargeST assets nếu thật sự cần dựng lại coordinate match;
5. tạo/generate coordinate crosswalk, OSM topology và artifacts;
6. build/run Docker;
7. train model, chạy benchmark và mở dashboard.

Không tự tải file nhiều GB mà không báo dung lượng, nguồn, license và đường dẫn đích. Nếu một file không có nguồn xác minh, không thay bằng file tương tự hoặc tọa độ ước lượng.

# F. Hoàn tất và tiêu chí chấp nhận

Sau khi sửa:

- Chạy kiểm tra cần thiết và benchmark trên PEMS04.
- Chạy `docker compose ... --build` theo đúng Compose của repo và xác minh Kafka → predictor → DB/API → dashboard.
- Kiểm tra không leakage, 307 sensor order, đủ 12 horizon × 3 metric (36 output), bounds hợp lệ, lỗi tính đúng khi từng target đến.
- Kiểm tra bản đồ bằng ID thật; báo rõ nếu coordinate coverage dưới 307.
- Ghi tất cả file đã tạo/sửa, lệnh setup cho Windows/Linux, nơi lưu model/report, performance/latency, số node map được, giới hạn và việc nào chưa hoàn tất.
- Không tuyên bố full realtime hoặc map đầy đủ nếu chỉ chạy replay hay chưa có tọa độ đáng tin cậy cho tất cả node.

# Chạy Option 4 trên K3s

Stack dùng Kafka, HDFS, Spark, MongoDB, cleaner và STID CPU. Crawler PeMS mặc định tắt khi áp manifest. Các ví dụ dưới đây là lệnh vận hành cho người triển khai.

## 1. Chuẩn bị model và dữ liệu

Từ PowerShell ở root repo, chuẩn bị môi trường có dependency của repo và PyTorch CPU. Huấn luyện trên PEMS04 lịch sử, xuất checkpoint NumPy 12 horizon và kiểm tra độ khớp với PyTorch. Bundle và báo cáo đi vào thư mục riêng của Option 4.

~~~powershell
& .venv/Scripts/python.exe -m pip install -e . -r requirements-stid.txt
& .\scripts\prepare_option4_model.ps1
~~~

| File | Nguồn |
|---|---|
| `mapping.csv` | `data/processed/d04_sensor_subset_269/option4/mapping.csv` |
| `distance.csv` | `data/processed/d04_sensor_subset_269/option4/distance_d04_subset.csv` |
| `stid_hybrid.npz` | `artifacts/d04_269/option4/stid_hybrid.npz` |
| `coordinates.csv` | Tạo với `scripts/build_option4_coordinates.py` từ nguồn tọa độ đã duyệt. Khóa là PeMS station ID và PEMS04 source ID. |
| `topology.json` | Tùy chọn. File nút giao được đối chiếu, có `source`, `verified: true`, `mapping_hash` và `junctions`. `incoming` và `outgoing` dùng compact model IDs; các ID tiếp theo ánh xạ vào `context_station_ids` theo thứ tự. Khi bật, ingest và online phải cùng nhận `VERIFIED_TOPOLOGY_PATH`. |

`scripts/build_option4_coordinates.py --help` liệt kê định dạng nguồn. Bản đồ chỉ vẽ các điểm có trạm khớp với crosswalk và bỏ các assignment tạm thời. Cleaner cũng loại junction chứa assignment tạm thời. Khi chưa có topology, forecast dùng fallback theo quan sát quá khứ hoặc baseline đủ điều kiện. [Thiết kế và tiêu chí nghiệm thu](../../docs/traffic-density-option-4-implementation-plan.md)

## 2. Chuẩn bị K3s

Dùng Linux trong WSL2 có systemd. Cài K3s với containerd tích hợp, tắt Traefik và ServiceLB, giữ Metrics Server và local-path provisioner. Dùng một môi trường chạy cluster và theo dõi tổng RAM của WSL, gồm cả bộ nhớ hệ điều hành khách. Cấu hình WSL và phiên bản K3s theo hướng dẫn chính thức. [WSL configuration](https://learn.microsoft.com/en-us/windows/wsl/wsl-config), [K3s install options](https://docs.k3s.io/installation/configuration)

Build image từ root repo bằng Docker hoặc công cụ build OCI tương thích. Import image vào K3s. Tắt runtime build khi bắt đầu đo stack để phần RAM build không chồng vào lúc demo.

~~~bash
docker build -t traffic-option4-app:dev -f stack/option4/Dockerfile.app .
docker build -t traffic-option4-spark:dev -f stack/option4/Dockerfile.spark .
docker save traffic-option4-app:dev traffic-option4-spark:dev -o /tmp/traffic-option4.tar
sudo k3s ctr images import /tmp/traffic-option4.tar
~~~

Tạo namespace và MongoDB Secret. Đặt `OPTION4_MONGO_PASSWORD` trong môi trường shell bằng một mật khẩu dài gồm ký tự an toàn cho URI (ví dụ tạo bằng `openssl rand -hex 24`). Lệnh cần kubeconfig trỏ tới K3s dev.

~~~bash
kubectl apply -f k8s/option4/namespace.yaml
kubectl -n traffic-option4 create secret generic option4-mongo \
  --from-literal=MONGO_INITDB_ROOT_USERNAME=traffic \
  --from-literal="MONGO_INITDB_ROOT_PASSWORD=$OPTION4_MONGO_PASSWORD" \
  --from-literal="MONGO_URI=mongodb://traffic:$OPTION4_MONGO_PASSWORD@mongo:27017/traffic?authSource=admin"
kubectl apply -k k8s/option4
kubectl -n traffic-option4 wait --for=condition=complete job/option4-topics --timeout=300s
~~~

Tạo thư mục và quyền HDFS trước khi Spark ghi. Chờ HDFS báo hai DataNode và thoát safe mode. Quyền HDFS này dành cho namespace demo dựa trên user `traffic`.

~~~bash
kubectl -n traffic-option4 exec namenode-0 -- /opt/hadoop/bin/hdfs dfsadmin -report
kubectl -n traffic-option4 exec namenode-0 -- /opt/hadoop/bin/hdfs dfs -mkdir -p /traffic
kubectl -n traffic-option4 exec namenode-0 -- /opt/hadoop/bin/hdfs dfs -chown traffic:supergroup /traffic
~~~

Nạp artifact bằng pod tạm. Các biến là đường dẫn tới artifact đã tạo ở bước 1, tính từ root repo. Sau khi upload, xóa pod tạm để trả 32 MiB ngân sách.

~~~bash
kubectl apply -f k8s/option4/upload-assets.yaml.example
kubectl -n traffic-option4 wait --for=condition=Ready pod/option4-assets --timeout=120s
kubectl -n traffic-option4 cp "$MAPPING_CSV" option4-assets:/assets/mapping.csv
kubectl -n traffic-option4 cp "$GRAPH_CSV" option4-assets:/assets/distance.csv
kubectl -n traffic-option4 cp "$MODEL_NPZ" option4-assets:/assets/stid_hybrid.npz
kubectl -n traffic-option4 cp "$COORDINATE_CSV" option4-assets:/assets/coordinates.csv
kubectl -n traffic-option4 delete pod option4-assets
kubectl -n traffic-option4 rollout restart deployment/online deployment/dashboard deployment/spark-driver
kubectl -n traffic-option4 port-forward service/dashboard 8000:8000
~~~

Nếu model hoặc HDFS chưa sẵn sàng, online hoặc Spark có thể restart trong lúc cài ban đầu. Dùng log để kiểm tra artifact, HDFS và topic. Spark executor phải nhìn thấy pod driver qua headless Service. Bản này dùng 1 driver và 2 executor, mỗi tiến trình Spark có 640 MiB heap và 384 MiB overhead.

## 3. Replay offline

Giữ Deployment `pems-ingest` ở 0 replica. Tạo bộ TXT giả lập có 64 tick và nạp vào PVC assets qua pod upload. Chọn scope mới cho mỗi lần thử để MongoDB, lake và checkpoint độc lập. Replay dùng nhóm topic riêng có tiền tố `traffic.replay`.

~~~bash
python scripts/replay_option4_fixture.py /tmp/traffic-option4-fixture
kubectl -n traffic-option4 patch configmap option4-config --type merge \
  -p '{"data":{"TRAFFIC_NAMESPACE":"replay-example"}}'
kubectl -n traffic-option4 rollout restart deployment/online deployment/dashboard deployment/spark-driver
~~~

Copy thư mục fixture vào `/assets/replay` qua pod upload. Có thể tạo replay Job từ template của Deployment ingest bằng lệnh dưới đây. Override volume state bằng `emptyDir` để ledger replay độc lập. Dùng tên Job mới khi chạy lại.

~~~bash
kubectl -n traffic-option4 get deployment pems-ingest -o json | jq '
  {apiVersion:"batch/v1",kind:"Job",metadata:{name:"option4-replay"},
   spec:{backoffLimit:1,template:(.spec.template
     | .spec.restartPolicy="Never"
     | .spec.containers[0].args=["--replay-dir","/assets/replay","--replay-delay","1"]
     | .spec.volumes |= map(if .name=="crawler-state" then {name:"crawler-state",emptyDir:{}} else . end))}}
' | kubectl -n traffic-option4 create -f -
~~~

Dashboard báo `replay-example`, dữ liệu thiếu và forecast sau warm-up. Kiểm tra `/api/network`, `/api/sensors/<station_id>` và `/api/analytics`. Backfill và baseline chạy theo ngày UTC. Bộ fixture mặc định rơi vào 2025-01-06.

Topology thử nghiệm [D04](../../data/geo/d04-junction-pilot.json) đo ba nút nhập/tách bằng ba trạm của model và sáu trạm PeMS bổ sung. Các trạm bổ sung chỉ gửi flow trong `junction_flows` để cleaner dùng làm dữ kiện, còn STID vẫn chạy trên 269 trạm. Có thể so sánh solver với giá trị gần nhất trên file PeMS đã lưu bằng `python scripts/replay_d04_junctions.py d04/D04 artifacts/d04_269/option4/junction-replay.json`. Bật topology cho live cần triển khai bản app có hỗ trợ `junction_flows` và nạp cùng phiên bản file cho cả ingest và online.

## 4. Batch, benchmark và recovery

### Traffic analytics từ PEMS04

`stack/option4/pems04_analytics.py` đọc tensor 269 trạm theo đúng thứ tự của mapping Option 4. Job ghi lịch sử và kết quả đầy đủ vào `/traffic/analytics-pems04/runs/<version>` trên HDFS. MongoDB chỉ giữ số đếm, kết quả MLlib và tối đa 200 bản ghi gần cuối kỳ của mỗi loại cho dashboard. API chọn bản PEMS04 mới nhất đã xuất bản hoàn chỉnh.

Để chạy lại, build Spark image theo Dockerfile hiện tại, chép `pems04_d04_subset.npz` vào PVC `option4-assets`, rồi dùng image đó trong một pod/job có cùng biến MongoDB, HDFS và các asset mount như Spark driver. Đặt `TRAFFIC_NAMESPACE=analytics-pems04` và `HADOOP_USER_NAME=traffic`. Lệnh chạy bên trong pod:

~~~bash
/opt/spark/bin/spark-submit --master 'local[1]' --driver-memory 640m \
  --conf spark.sql.shuffle.partitions=4 \
  --conf spark.hadoop.dfs.client.use.datanode.hostname=true \
  /app/stack/option4/pems04_analytics.py /assets/pems04_d04_subset.npz /assets/mapping.csv
~~~

Cluster dùng lát 5 phút có nhiều trạm có tốc độ dưới 30 mph nhất trong ngày cuối và công bố mốc lát đó. Anomaly và drift dùng 42 ngày đầu để tính seasonal baseline và 17 ngày cuối để chấm. MLlib so sánh dự báo 15 phút cho flow, speed, occupancy và density theo tách thời gian 70/30, lấy một origin mỗi 15 phút. Timestamps dùng lịch PEMS04 của repo, bắt đầu từ 2018-01-01 00:00 giờ Pacific theo chu kỳ 5 phút.

### Job batch cho lịch sử live hoặc replay

~~~bash
kubectl -n traffic-option4 exec deployment/dashboard -- python -m traffic_density.option4.jobs baseline --from 2025-01-06 --to 2025-01-07
kubectl -n traffic-option4 exec deployment/dashboard -- python -m traffic_density.option4.jobs backfill --from 2025-01-06 --to 2025-01-07 --run-id correction-01
bash k8s/option4/run-heavy.sh analytics
bash k8s/option4/run-heavy.sh graph
bash k8s/option4/run-heavy.sh ml
bash k8s/option4/run-heavy.sh quality
bash k8s/option4/run-heavy.sh compact
~~~

Job baseline hằng ngày gửi yêu cầu MongoDB cho Spark driver hiện hữu. Với scope live, serving giữ cửa sổ gần đây trong MongoDB và giữ lịch sử đã archive trong HDFS. Tick cũ chỉ được đặt hạn sau khi batch thấy bản clean đã archive. Crawler chỉ dọn bản TXT cục bộ sau khi Spark kiểm tra checksum gốc trong HDFS. Analytics và job nặng dùng script chuyển chế độ chạy. Script giữ lock trên máy điều phối, chờ driver và executor cũ thoát, chạy batch tuần tự với cùng ngân sách, rồi khôi phục Spark live. Chạy script từ một máy điều phối duy nhất. Kafka, ingest, cleaner, STID và serving tiếp tục chạy. Spark dùng lại checkpoint HDFS sau khi resume. Dashboard hiển thị độ cũ của Spark trong thời gian tạm dừng. Retention Kafka khởi điểm 72 giờ và cần đủ cho backlog thực tế. Có thể dùng `run-heavy.sh modes <hdfs-path>` với các JSON file nhỏ chứa `station_id`, `timestamp`, `density` để minh họa Append, Update và Complete.

Các command chạy benchmark trên lịch sử cần một phiên bản Silver/Gold đã publish. Bộ dữ liệu nhỏ chỉ đủ kiểm chứng phép tính và execution plan. Dùng phạm vi dữ liệu lớn hơn để đo tốc độ và shuffle. MLlib cần đủ các cặp observation và label theo thời gian. `quality` cần baseline đã publish trước thời điểm ingest của các quan sát được chấm, do đó một fixture chỉ có một ngày thường chỉ tạo được báo cáo trống.

Xem log Spark và port-forward Spark UI để lưu physical plan, executor và checkpoint progress. Chạy lệnh PowerShell bên dưới để lấy mẫu working set WSL và bộ nhớ từng pod qua Metrics Server. Dừng các distro và container khác trước khi đo vì VmmemWSL tổng hợp các workload của WSL. Mỗi lần đo dùng file CSV riêng. Kiểm tra thêm swap, OOM, thời gian đọc bù và giá trị đầu ra trước/sau retry theo kế hoạch. [Kết quả kiểm tra offline](../../docs/option4-offline-verification.md)

~~~powershell
& .\scripts\measure_option4_ram.ps1 -Scenario replay -Minutes 60 -Output logs/option4-memory-replay.csv
~~~

## 5. Bật crawl thật khi cần vận hành

Dùng scope `live`, các artifact đúng phiên bản và restart các Deployment dùng ConfigMap sau khi đổi từ replay. Crawler chỉ gọi PeMS sau khi scale `pems-ingest` lên 1 replica. Xác nhận trước vị trí dữ liệu, HDFS còn chỗ và Kafka topic sẵn sàng. Giữ benchmark và replay ở namespace dữ liệu riêng.

~~~bash
kubectl -n traffic-option4 patch configmap option4-config --type merge -p '{"data":{"TRAFFIC_NAMESPACE":"live"}}'
kubectl -n traffic-option4 rollout restart deployment/online deployment/dashboard deployment/spark-driver
kubectl -n traffic-option4 scale deployment/pems-ingest --replicas=1
~~~

Bằng chứng live, RAM đỉnh K3s, thời gian catch-up, failover HDFS và phục hồi Spark cần lấy khi môi trường nghiệm thu được khởi động. Việc huấn luyện offline không xác nhận độ chính xác trên PeMS live.

# Chạy Traffic Density Prediction trên Kubernetes

Tài liệu này hướng dẫn chạy toàn bộ stack PEMS04 trên Kubernetes local bằng Minikube: Kafka, PostgreSQL, Spark batch/streaming, predictor, producer và dashboard API.

> Chạy các lệnh PowerShell bên dưới tại thư mục gốc `Traffic-Density-Prediction`, trừ khi có ghi chú khác. Không thêm dấu `\` vào cuối lệnh trong PowerShell.

## 1. Cài công cụ và khởi động Minikube

Cần Docker Desktop ở chế độ Linux containers, Minikube và kubectl. Nếu chưa cài Minikube/kubectl, mở PowerShell và chạy:

```powershell
winget install -e --id Kubernetes.minikube
winget install -e --id Kubernetes.kubectl
```

Đóng rồi mở lại PowerShell sau khi cài. Mở Docker Desktop, chờ Docker chạy, rồi khởi động cluster:

```powershell
minikube start --driver=docker
kubectl get nodes
```

Node cần có trạng thái `Ready`. Nếu cluster đã được tạo trước đó thì `minikube start` khởi động lại cluster hiện có.

## 2. Chuẩn bị model

Image ứng dụng cần file `artifacts/model.joblib`. File này không được Git theo dõi, vì vậy sau khi clone repo hãy tạo lại model:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python scripts/train_model.py --train-ticks 500 --eval-ticks 200
```

Xác nhận file `artifacts/model.joblib` đã được tạo trước khi build image.

## 3. Build image và nạp vào Minikube

Ứng dụng cần hai image: image Python cho producer, predictor, API và bridge; image Spark chứa các script batch/streaming.

```powershell
docker build -f stack/Dockerfile.app -t pems04-lambda-app:local .
minikube image load pems04-lambda-app:local
docker build -f k8s/spark.Dockerfile -t pems04-spark:local .
minikube image load pems04-spark:local
```

Nếu thay đổi source code, Dockerfile, model hoặc script Spark, build và nạp lại image tương ứng trước khi restart workload.

## 4. Tạo namespace, storage và cấu hình

Namespace chỉ cần tạo một lần cho mỗi cluster. Nếu namespace đã tồn tại, bỏ qua lệnh tạo.

```powershell
kubectl create namespace traffic
kubectl apply -f .\k8s\storage.yaml
```

Chờ PVC đã khai báo trong `storage.yaml` chuyển sang `Bound`:

```powershell
kubectl get pvc -n traffic
```

Tạo ConfigMap chứa dashboard và SQL schema:

```powershell
$files = @('--from-file=dashboard.html=stack/dashboard.html', '--from-file=001_schema.sql=stack/sql/001_schema.sql')
if (Test-Path data/geo/sensor_coordinates.csv) {
    $files += '--from-file=sensor_coordinates.csv=data/geo/sensor_coordinates.csv'
}
kubectl create configmap traffic-static -n traffic @files
```

Để hiển thị cả 307 cảm biến D04, chạy hai lệnh dưới đây trước khi tạo ConfigMap. Lệnh thứ hai tạo lại `data/geo/sensor_coordinates.csv`. Hãy giữ riêng bảng tọa độ cũ nếu dùng nguồn khác.

```powershell
python scripts/fetch_ramp_data.py
python scripts/build_d04_coordinates.py
```

Trong dữ liệu tháng 1/2018, 285 cảm biến có chuỗi lưu lượng khớp duy nhất với một trạm trong 8.928 bước. Với 22 cảm biến có nhiều trạm trùng chuỗi, script ước tính vị trí theo tuyến, hướng và khoảng cách dọc tuyến từ các cảm biến lân cận. Tất cả các điểm dùng cùng kiểu hiển thị. Khi chọn một điểm ước tính, cửa sổ thông tin ghi rõ vị trí ước tính và không gán mã trạm. Chỉ dùng các vị trí này để minh họa. Không dùng chúng làm bằng chứng về kết nối giao thông hay ràng buộc bảo toàn lưu lượng.

Tạo Secret demo cho PostgreSQL:

```powershell
kubectl create secret generic traffic-db -n traffic --from-literal=username=traffic --from-literal=password=traffic_demo --from-literal=database=traffic
```

Nếu ConfigMap hoặc Secret đã tồn tại, không tạo lại; có thể kiểm tra bằng:

```powershell
kubectl get configmap,secret -n traffic
```

Áp dụng cấu hình môi trường của ứng dụng:

```powershell
kubectl apply -f .\k8s\app-config.yaml
```

## 5. Khởi chạy stack

Tạo Kafka, PostgreSQL, API, bridge, predictor, producer, Spark streaming và Job `prepare-batch`:

```powershell
kubectl apply -f .\k8s\stack.yaml
kubectl get pods -n traffic
```

Chờ `prepare-batch` hoàn tất. Job này tạo dữ liệu lịch sử cho Spark batch; có thể mất vài phút:

```powershell
kubectl wait --for=condition=complete job/prepare-batch -n traffic --timeout=30m
```

Sau đó chạy Spark batch:

```powershell
kubectl apply -f .\k8s\spark-batch.yaml
kubectl wait --for=condition=complete job/spark-batch -n traffic --timeout=30m
```

`prepare-batch` và `spark-batch` ở trạng thái `Completed` là bình thường: chúng là job chạy xong rồi dừng. Các dịch vụ liên tục như API, Kafka, PostgreSQL, producer, predictor, bridge và `spark-speed` cần ở trạng thái `Running`.

## 6. Mở dashboard

Đợi API sẵn sàng (`1/1 Running`), rồi mở cổng từ cluster về máy local:

```powershell
kubectl port-forward -n traffic service/api 8000:8000
```

Giữ cửa sổ PowerShell này mở và truy cập <http://localhost:8000>. Dừng port-forward bằng `Ctrl+C`; các pod trong cluster vẫn chạy.

## 7. Theo dõi và xử lý lỗi

Xem trạng thái pod, job, PVC:

```powershell
kubectl get pods -n traffic
kubectl get jobs -n traffic
kubectl get pvc -n traffic
```

Xem chi tiết một pod không khởi động:

```powershell
kubectl describe pod <ten-pod> -n traffic
```

Xem log, ví dụ API hoặc producer:

```powershell
kubectl logs deployment/api -n traffic
kubectl logs deployment/producer -n traffic
```

Nếu lệnh `kubectl` báo không kết nối được API server, kiểm tra Docker Desktop rồi chạy:

```powershell
minikube status
minikube start --driver=docker
minikube update-context
kubectl get nodes
```

Nếu pod ở trạng thái `Pending`, dùng `kubectl describe pod` để xem sự kiện; nguyên nhân thường gặp là Minikube thiếu RAM/CPU hoặc PVC chưa `Bound`.

## 8. Chạy lại sau này

Nếu cluster và namespace vẫn còn, không cần tạo lại ConfigMap, Secret, PVC hay chạy lại batch job. Mở Docker Desktop rồi:

```powershell
minikube start --driver=docker
kubectl get pods -n traffic
kubectl port-forward -n traffic service/api 8000:8000
```

Nếu pod chưa chạy sau khi Minikube khởi động, xem log/trạng thái bằng các lệnh ở mục 7. Nếu đã xóa cluster hoặc namespace, thực hiện lại từ mục 1 đến mục 6.

## Lưu ý

- Đây là cấu hình demo local, dùng một broker Kafka và mật khẩu PostgreSQL mẫu `traffic_demo`; không dùng các giá trị này cho môi trường công khai.
- PVC của Minikube nằm trên máy đang chạy cluster. Thành viên khác cần cluster và storage riêng, hoặc cả nhóm phải triển khai lên một cluster dùng chung.
- Cấu hình app đóng gói `data/raw/` trong image. `.dockerignore` không được loại trừ thư mục `data/`, và `stack/Dockerfile.app` cần lệnh `COPY data/raw /app/data/raw`.

# App phân loại ảnh

Ứng dụng Streamlit dùng MobileNetV3-Small fine-tune trên bộ ảnh của bạn. App hỗ trợ mọi bộ dữ liệu có từ hai lớp trở lên; hiện repo chưa kèm dữ liệu hay checkpoint nên cần train trước khi xem dự đoán.

## 1. Chuẩn bị dữ liệu

Đặt ảnh theo cấu trúc `ImageFolder`; thư mục con chính là tên lớp:

```text
data/
  train/
    lop_a/...
    lop_b/...
  val/
    lop_a/...
    lop_b/...
```

Giữ các ảnh từ cùng video, buổi chụp hoặc địa điểm trong cùng một split để giảm rò rỉ. Tạo thêm `data/test/` riêng và chỉ dùng sau khi đã chốt model. Ghi nguồn và giấy phép dữ liệu trong `REPORT.md`.

## 2. Cài đặt và train

Với bộ Wonders of the World đã tải vào `data/Wonders of World`, tạo ba split trước:

```powershell
python split_dataset.py
```

Lệnh giữ nguyên thư mục ảnh gốc, chép ảnh theo lớp vào `data/train/`, `data/val/`, `data/test/` theo tỉ lệ 70/15/15 (seed 42), và ghi số lượng vào `data/split_summary.csv`. Chỉ chia lại khi cần bằng `python split_dataset.py --force`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --data data --epochs 8
```

Trên máy không có GPU, train vẫn chạy bằng CPU nhưng có thể lâu. Lệnh tải trọng số MobileNetV3 pretrained lần đầu để fine-tune; cần Internet ở bước đó. Checkpoint tốt nhất theo accuracy trên validation được lưu tại `models/image_classifier.pth`; lịch train ở file `.history.json` cùng thư mục.

## 3. Chạy app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Tải JPG, PNG hoặc WebP lên. App hiện lớp đứng đầu, điểm softmax và tối đa ba lớp có điểm cao nhất. Điểm softmax không phải xác suất đã hiệu chuẩn. Chọn ngưỡng quyết định trên validation nếu app cần từ chối ảnh độ tin cậy thấp; đo kết quả cuối trên test độc lập.

## 4. Đánh giá trên test

Sau khi đã chốt checkpoint trên validation, đánh giá riêng trên test bằng:

```powershell
.\.venv\Scripts\python.exe evaluate.py --data data --checkpoint models/image_classifier.pth --output-dir docs
```

Lệnh lưu metric tổng hợp, dự đoán từng ảnh và ma trận nhầm lẫn trong `docs/`.

## Giới hạn

Model dùng resize/crop giữa ảnh về 224×224 và có thể bỏ sót đặc điểm ở rìa ảnh. Chất lượng phụ thuộc dữ liệu, cách chia tập và độ đa dạng lớp. `val_accuracy` trong lịch train không thay cho phép đo test trong bài lab.

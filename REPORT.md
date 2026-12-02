# Wonders of the World Image Classifier

## 1. Ý tưởng

App web nhận ảnh một kỳ quan, dự đoán một trong 12 lớp địa danh, rồi hiển thị điểm softmax và ba lớp đứng đầu. Người dùng mục tiêu là người học muốn thử phân loại ảnh du lịch trên máy cá nhân. Accuracy trên tập test giữ riêng là 0.9374, dùng làm số đo tham khảo cho khả năng phân loại; ngưỡng chấp nhận chưa được đặt trước khi đo nên kết quả này chưa phải cam kết chất lượng triển khai.

## 2. Dữ liệu (data card)

Nguồn dữ liệu là [Wonders of the World Image Classification trên Kaggle](https://www.kaggle.com/datasets/balabaskar/wonders-of-the-world-image-classification), tải về thư mục `data/Wonders of World/`. Người tạo dataset ghi rằng ảnh được lấy từ Google Images ([thảo luận Kaggle](https://www.kaggle.com/general/322857)); tập có 3.846 ảnh jpg trong 12 lớp, từ 158 đến 394 ảnh mỗi lớp. Nhãn được lấy từ tên thư mục lớp; chưa có ghi nhận về người tạo nhãn hoặc quy trình kiểm tra nhãn gốc. Script `split_dataset.py` xáo trộn có seed 42 và sao chép theo lớp thành train 2.691 ảnh, val 580 ảnh, test 575 ảnh; kết quả từng lớp ở `data/split_summary.csv`. Việc chia ngẫu nhiên theo ảnh không bảo đảm tách theo địa điểm, buổi chụp hoặc nguồn ảnh, nên có thể còn tương quan và rò rỉ giữa các tập. Trang dataset không cung cấp giấy phép có thể xác minh trong quá trình làm báo cáo; giấy phép của các ảnh gốc chưa rõ. Không đưa ảnh dataset lên repo. Chưa rà soát thủ công toàn bộ nhãn và ảnh.

## 3. Model và train

Bài toán là phân loại ảnh đa lớp với MobileNetV3-Small từ torchvision, khởi tạo bằng trọng số pretrained ImageNet rồi fine-tune trên tập train. Đây là model gọn để thử nghiệm trên máy cá nhân; phép biến đổi train gồm random resized crop và lật ngang, còn đánh giá dùng resize và center crop về 224×224. Log hiện có ghi nhận 5 epoch, batch size 32, AdamW với learning rate 0.001 và seed 42; chạy trên CUDA nếu có, nếu không thì CPU. Accuracy validation cao nhất trong log là 0.9466 (epoch 2; epoch 5 cũng đạt mức tương đương). Checkpoint được lưu tại `models/image_classifier.pth` và lịch train tại `models/image_classifier.history.json`.

## 4. Đo trung thực

Kết quả test: Accuracy = 0.9374. Đánh giá một lần trên 575 ảnh với checkpoint được chọn theo validation ở epoch 2: 539 ảnh đúng và 36 lỗi. Macro precision = 0.9439, macro recall = 0.9381, macro F1 = 0.9396. Log đầy đủ ở `docs/test-metrics.json`, dự đoán từng ảnh ở `docs/test-predictions.csv`, và ma trận nhầm lẫn ở `docs/test-confusion-matrix.csv`. Ba lỗi minh hoạ: ảnh Burj Khalifa có dáng tháp nhọn bị đoán thành Eiffel Tower (55.4%); ảnh Chichen Itza chụp tường đá thấp, có watermark và nền cỏ bị đoán thành Stonehenge (91.0%); ảnh Roman Colosseum với các tầng vòm lặp lại bị đoán thành Eiffel Tower (68.0%). Đây là quan sát trực quan, chưa chứng minh nguyên nhân nội tại của model. Tập test được giữ riêng khỏi lựa chọn checkpoint.

![Ba ví dụ dự đoán sai trên tập test](docs/test-errors.png)

## 5. App

App Streamlit cho phép tải JPG, JPEG, PNG hoặc WebP lên, xem ảnh, lớp dự đoán đứng đầu, điểm softmax và tối đa ba lớp có điểm cao nhất. App nạp checkpoint từ `models/image_classifier.pth`. Ba ảnh demo ghi lại giao diện ban đầu, ảnh Eiffel Tower được tải lên và kết quả dự đoán. Bộ ảnh demo hiện minh hoạ một lượt dự đoán đúng; chưa có ảnh demo riêng cho trường hợp khó hoặc dự đoán sai.

Demo: `docs/demo1.png`, `docs/demo2.png`, `docs/demo3.png`.

## 6. Thử nghiệm thêm (tuỳ chọn)

Chưa thực hiện thử nghiệm thêm hoặc baseline zero-shot; mục này sẽ được bổ sung nếu có so sánh cấu hình trên cùng tập validation.

## 7. Hạn chế và bước tiếp

Dữ liệu có thể lệch miền so với ảnh người dùng tải lên; nền, góc chụp, mùa và chất lượng ảnh mới có thể làm model nhầm lớp. Chia ngẫu nhiên theo ảnh chưa xác nhận được mức độc lập theo nguồn, nhãn gốc chưa được rà soát đầy đủ, giấy phép ảnh chưa rõ, và softmax không phải xác suất đã hiệu chuẩn. Bước tiếp theo là xác minh quyền sử dụng ảnh, tạo split theo nguồn nếu có metadata, và bổ sung demo cho trường hợp khó hoặc dự đoán sai.

## 8. Cách chạy lại

Từ thư mục gốc repo trên Windows, cài thư viện, tạo split (nếu cần), train, đánh giá test và chạy ứng dụng bằng các lệnh sau. Dữ liệu gốc được giữ trong `data/Wonders of World/`; `--force` sẽ thay các thư mục split đã có. Lần train đầu cần tải trọng số pretrained từ Internet. Checkpoint và log train ở `models/`; metric và dự đoán test được lưu trong `docs/`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe split_dataset.py
.\.venv\Scripts\python.exe train.py --data data --epochs 5
.\.venv\Scripts\python.exe evaluate.py --data data --checkpoint models/image_classifier.pth --output-dir docs
.\.venv\Scripts\python.exe -m streamlit run app.py
```

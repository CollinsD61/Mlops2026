# BÁO CÁO TỔNG HỢP TIẾN TRÌNH HUẤN LUYỆN MÔ HÌNH PNEUMONIA MLOPS

Tài liệu này tổng hợp chi tiết toàn bộ quá trình xử lý dữ liệu, các bước huấn luyện mô hình, thông tin tập dữ liệu đầu vào và các tệp mô hình đầu ra đã được thực thi thành công trong hệ thống.

---

## 1. Sơ đồ Luồng Pipeline MLOps Hoàn Chỉnh

Dưới đây là luồng xử lý tự động khép kín đã được thiết kế và thực thi:

```mermaid
graph TD
    A[Raw Data: data/raw] -->|1. Tự động kiểm tra & xử lý| B(preprocessing.py)
    B -->|Resize 224x224, nén JPEG| C[Processed Data: data/processed]
    C -->|2. DataLoader nạp dữ liệu| D(train.py)
    D -->|3. Gọi vòng lặp huấn luyện| E(trainer.py)
    E -->|Lưu trọng số tốt nhất| F[models/pneumonia_model.pth]
    F -->|4. Tự động biên dịch & xuất| G(export.py)
    G -->|Tối ưu hóa ONNX Runtime| H[models/pneumonia_model.onnx]
    H -->|5. Nạp trực tiếp phục vụ API| I[FastAPI Serving: deployment/app.py]
```

---

## 2. Dữ Liệu Huấn Luyện Đã Sử Dụng (Training Dataset)

Mô hình được huấn luyện trên tập dữ liệu ảnh X-quang lồng ngực phân loại bệnh Viêm phổi (Pneumonia) thực tế.

* **Nguồn dữ liệu gốc:** Nằm trong thư mục `data/raw/` được phân chia sẵn thành 2 tập:
  * **Tập Train (Huấn luyện):** 5,232 ảnh.
  * **Tập Test (Đánh giá/Validation):** 624 ảnh.
* **Các nhãn lớp (Classes):** Phân loại nhị phân gồm 2 lớp:
  * `NORMAL`: Phổi bình thường không bị bệnh.
  * `PNEUMONIA`: Phổi bị viêm (mắc bệnh).

### Các bước Tiền xử lý Dữ liệu đã thực hiện:
Để tối ưu hóa tài nguyên đĩa và tăng tốc độ đọc dữ liệu của DataLoader, tệp `preprocessing.py` đã thực hiện:
1. Đọc toàn bộ ảnh chụp từ thư mục `data/raw/train` và `data/raw/test`.
2. Chuyển đổi định dạng ảnh sang hệ màu chuẩn **RGB**.
3. Thay đổi kích thước ảnh (Resize) về kích thước đồng nhất **$224 \times 224$ pixels**.
4. Lưu ảnh đã tối ưu sang thư mục tương ứng trong **`data/processed/`** dưới dạng ảnh nén JPEG chất lượng cao (85%).

---

## 3. Quy Trình Các Bước Tiến Hành Huấn Luyện (Training Steps)

Khi khởi chạy lệnh `python train.py`, các bước sau đã diễn ra hoàn toàn tự động:

* **Bước 1: Nạp cấu hình (`config.yaml`)**
  * Đọc các siêu tham số huấn luyện (learning rate, batch size, epochs, kích thước ảnh) từ tệp cấu hình trung tâm.
* **Bước 2: Chuẩn bị DataLoader**
  * Khởi tạo class `PneumoniaDataset` để chuyển đổi ảnh chụp đã xử lý thành các PyTorch Tensor chuẩn hóa (Pixel values nằm trong khoảng $[0, 1]$).
  * Tạo `DataLoader` với cấu hình `batch_size: 16` để chia nhỏ dữ liệu huấn luyện theo từng lô.
* **Bước 3: Khởi tạo Kiến trúc mạng (`PneumoniaModel`)**
  * Sử dụng mạng CNN (Convolutional Neural Network) tùy chỉnh gồm 2 khối Convolutional layers (Conv2d -> ReLU -> MaxPool2d), đi kèm Adaptive Average Pooling và một tầng kết nối đầy đủ (Linear classifier) để phân loại nhị phân (2 classes).
* **Bước 4: Huấn luyện & Đánh giá tuần tự (`PneumoniaTrainer`)**
  * Huấn luyện mô hình qua **3 epochs** bằng thuật toán tối ưu **Adam** (Learning Rate: `0.001`) và hàm mất mát **CrossEntropyLoss**.
  * Sau mỗi epoch, tiến hành chạy tập Đánh giá (Validation) trên 624 ảnh test độc lập để tính toán độ chính xác (Accuracy).
  * **Cơ chế Early Saving:** Tự động so sánh độ chính xác và chỉ lưu đè trọng số lên đĩa nếu mô hình ở epoch hiện tại có kết quả tốt hơn epoch trước đó.
  * **Kết quả đạt được:** Độ chính xác tập val đạt **`62.66%`** ở Epoch 2 và mô hình tốt nhất này đã được ghi lại.

---

## 4. Các Tệp Đầu Ra (Output Artifacts)

Kết thúc tiến trình huấn luyện và xuất khẩu, các tệp sau đã được tạo và lưu trữ thành công trong thư mục **`models/`**:

1. **`models/pneumonia_model.pth`** (Dung lượng: ~23 KB)
   * **Mô tả:** Tệp trọng số PyTorch gốc (State Dict). Tệp này lưu trữ các tham số trọng số của mạng neural dưới dạng tensor của PyTorch.
   * **Mục đích:** Dùng để tiếp tục huấn luyện (Fine-tuning) trong tương lai hoặc chạy thử nghiệm trực tiếp trên PyTorch.
2. **`models/pneumonia_model.onnx`** (Dung lượng: ~13 KB)
   * **Mô tả:** Tệp mô hình đã được biên dịch sang định dạng chuẩn chung **ONNX** (Open Neural Network Exchange).
   * **Mục đích:** Sử dụng làm tệp chạy chính cho API Production. Nó độc lập hoàn toàn với PyTorch và được tối ưu hóa tốc độ cực cao bằng ONNX Runtime.
3. **`models/pneumonia_model.onnx.data`** (Dung lượng: ~20 KB)
   * **Mô tả:** Tệp lưu trữ dữ liệu trọng số nhị phân đi kèm của mô hình ONNX khi xuất khẩu bằng công nghệ mới của PyTorch 2.x.
   * **Mục đích:** Đi kèm bắt buộc với tệp `.onnx` ở trên để ONNX Runtime có thể load đầy đủ các trọng số.

---

## 5. Hướng Dẫn Nâng Cao Độ Chính Xác Trong Tương Lai

Để huấn luyện lại mô hình đạt độ chính xác thực tế cao hơn (ví dụ trên 90%):
1. Mở tệp [config.yaml](file:///d:/WorkSpace/AI-Projects/pneumonia-mlops/config/config.yaml).
2. Sửa tham số `epochs` thành `30` hoặc `50`.
3. Chạy lệnh:
   ```bash
   python train.py
   ```
4. Hệ thống sẽ tự động thực hiện lại toàn bộ 5 bước trên và cập nhật các tệp đầu ra trong thư mục `models/` với độ chính xác tối ưu mới nhất!

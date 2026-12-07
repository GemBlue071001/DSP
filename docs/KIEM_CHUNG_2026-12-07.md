# Kiểm chứng kỹ thuật ngày 07/12/2026

Môi trường: Windows, Python 3.12.8, PyTorch 2.5.1+cu118, NVIDIA GeForce RTX 3050 8 GB. `audio-separator` 0.49.1, hai checkpoint Resurrection và YAML tương ứng được tải từ registry; FFmpeg và audioread đã được cài để kiểm tra. Trọng số không được commit.

- 5 test ban đầu đạt trước khi sửa; sau sửa `python -m pytest -q`: 9 test đạt.
- Demo mask=1 trên tín hiệu tổng hợp 4 giây: 176400 mẫu/kênh, RMSE 2,6210 × 10⁻⁸, max |error| 2,3842 × 10⁻⁷.
- Đã train U-Net 1 epoch và resume đến epoch 2 trên hai bài sin tổng hợp (mỗi bài 4 stem; không phải MUSDB), sau đó chạy suy luận, giảm crowd và ghi CSV cho đủ 4 điều kiện toy.
- Đã tải và suy luận hai checkpoint BS-RoFormer trên GPU với mixture toy; model instrumental xuất đích `other`, được adapter lưu dưới tên instrumental. Đã chạy ma trận bốn điều kiện toy với đầu ra model thật.
- Không có MUSDB18-HQ, crowd thu thật hoặc tập concert có nhãn trong môi trường; chưa train/đánh giá trên dữ liệu đó. Chưa chạy notebook trong phiên Google Colab thực. Kết quả toy không là kết quả cuối kỳ; không suy ra chất lượng thực nghiệm hay so sánh tốc độ từ chúng.

Các WAV/CSV phát sinh ở `outputs/check_demo`, `outputs/smoke_experiment`, checkpoint smoke và cache pretrained được loại khỏi Git. Để thu kết quả nghiên cứu, làm theo README và ghi lại provenance, phần cứng, split và điều kiện cho từng bài.

# Concert DSP — baseline 2 tuần (bản kỹ thuật khởi động)

**Mục tiêu**: mô hình hóa bản thu concert thành spectrogram, ước lượng **2 nguồn** (`vocals`, `instrumental`), thử giảm crowd riêng và đánh giá bằng SI-SDR. Dự án này là **starter triển khai**, không phải kết quả cuối kỳ và **không bao gồm** dữ liệu MUSDB18-HQ/trọng số BS-RoFormer.

## 1. Thành phần đã viết

- `concert_dsp/dsp.py`: STFT → mask → iSTFT, Hann 2048, hop 512, 44.1k; kiểm chứng **mask=1** theo đúng chiều dài gốc; spectral mask giảm nhiễu từ khoảng nền ban đầu.
- `concert_dsp/unet.py`: **U-Net nhỏ tự viết**, dự đoán 2 mặt nạ độc lập, giữ phase mixture; không ép `M_v+M_i=1` để tránh buộc crowd vào nhạc.
- `concert_dsp/train.py`: đọc MUSDB18-HQ `train/<song>/{vocals,bass,drums,other}.wav`; đặt `instrumental_ref=bass+drums+other`, chia train/validation **theo bài hát**.
- `concert_dsp/infer_unet.py`: suy luận theo đoạn có overlap-add, xuất `vocals_raw.wav` và `instrumental_raw.wav`.
- `concert_dsp/infer_bsroformer.py`: adapter sử dụng **2 trọng số BS-RoFormer chuyên biệt**, một cho giọng hát và một cho nhạc nền (không lấy phần dư). Sử dụng bộ xử lý STFT gốc của checkpoint qua `audio-separator`.
- `concert_dsp/simulate.py`, `run_demo.py`: tạo nguồn âm **tổng hợp rất đơn giản** và crowd ở SNR không crowd, −5, 0, +5 dB; kiểm tra SI-SDR trước/sau bộ mask giảm crowd.
- `concert_dsp/evaluate.py`: đo SI-SDR với tham chiếu thật; nếu không có nguồn tham chiếu **không được chấm SI-SDR**.

> **Cực kỳ quan trọng:** thư mục `outputs/demo` sử dụng `raw = reference + 0.5*crowd` để kiểm thử độc lập bước lọc crowd. Đây là **oracle proxy**, KHÔNG PHẢI đầu ra U-Net/BS-RoFormer. Các điểm ở demo **không phải** điểm tách nguồn concert. Các âm thanh là nhạc tổng hợp, không phải giọng ca sĩ thật.

## 2. Cài đặt

Python 3.10–3.12; dùng môi trường ảo riêng. CPU có thể chạy thử DSP/U-Net (huấn luyện thực tế nên có GPU).

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

Chạy tại **thư mục gốc** project:

```bash
python -m pytest -q
python -m concert_dsp.run_demo --output outputs/demo
```

Sau đó mở `outputs/demo/stft_identity.json`, `crowd_ablation.csv`, các tệp WAV trong từng mức SNR. Trong các số liệu, giá trị delta âm (nếu có) là bằng chứng mask làm hỏng nguồn, **không được lược bỏ**.

## 3. Huấn luyện và suy luận U-Net

Tải MUSDB18-HQ hợp pháp rồi giải nén theo cấu trúc `datasets/musdb18hq/train/<song>/...`. **Không dùng test để train**.

```bash
python -m concert_dsp.train --data-root datasets/musdb18hq --epochs 5 --batch-size 2 --limit-songs 20
python -m concert_dsp.infer_unet --checkpoint outputs/train/unet_best.pt --input example.wav --output-dir outputs/unet
```

Mặc định U-Net sử dụng 44,1 kHz, Hann 2048 mẫu, hop 512 mẫu. Loss ban đầu là waveform L1 để có baseline tối giản. Chỉ được gọi là mô hình đã huấn luyện sau khi lệnh train hoàn tất và lưu checkpoint. Giới hạn hiện tại: chưa có phòng vang đa dạng/crowd augmentation trong train; cần thử nghiệm thực tế và điều chỉnh.

## 4. BS-RoFormer với nguồn checkpoint rõ ràng

Cài riêng CLI `audio-separator` và kiểm tra tính sẵn có của model trước khi chạy (checkpoint có thể tải lớn):

```bash
pip install audio-separator
python -m concert_dsp.infer_bsroformer --input example.wav --output-dir outputs/bsroformer --dry-run
python -m concert_dsp.infer_bsroformer --input example.wav --output-dir outputs/bsroformer
```

Đề xuất tên checkpoint theo model registry của `python-audio-separator`:

- Vocals: `bs_roformer_vocals_resurrection_unwa.ckpt`
- Instrumental: `bs_roformer_instrumental_resurrection_unwa.ckpt`

Hai checkpoint riêng cùng **kiến trúc BS-RoFormer**. Đo thời gian tổng khi chạy cả hai; phải **khai báo minh bạch** sử dụng hai checkpoint chứ không đánh đồng với một model hai đầu ra. Xác minh giấy phép từng checkpoint trước khi sử dụng/đăng kèm; project không phân phối trọng số.

Nguồn: https://github.com/qiuqiangkong/music_source_separation và https://github.com/nomadkaraoke/python-audio-separator . Giữ pre/postprocess đúng theo checkpoint, **không chèn cấu hình STFT của U-Net** vào nhánh này.

## 5. Chấm theo đúng góp ý thầy

So sánh E0=U-Net, E1=BS-RoFormer, mỗi mô hình *trước/sau spectral crowd mask*, với 4 điều kiện (không crowd, SNR −5, 0, +5 dB). Với mỗi cấu hình cần lưu nguồn vocals và instrumental có cùng vang như thành phần sạch trong mixture; cùng số mẫu/samplerate/độ trễ. Không chọn lại mask theo test. Giữ danh sách clip/seed cố định; báo cáo SI-SDR riêng từng nguồn, ΔSI-SDR sau-trước, thời gian xử lý trên cùng GPU/CPU. Dùng thử nghe cho concert thật và ghi hiện tượng mất giọng khi khán giả hát theo, mất tiếng trống, tiếng kim loại. Mốc +1 dB chỉ là **mục tiêu**.

## 6. Thứ tự triển khai 14 ngày

| Ngày | Công việc | Kết quả |
| --- | --- | --- |
| 1–3 | Cấu hình, test STFT-iSTFT, tải dữ liệu | Sai số mask=1, WAV mô phỏng |
| 4–7 | Train U-Net nhỏ, checkpoint | WAV vocals/instrumental; lỗi/đồ thị train |
| 8–9 | Tích hợp hai BS-RoFormer; xây 4 điều kiện SNR | WAV hai model và refs |
| 10–11 | Crowd mask cố định + phép đối chứng không crowd | WAV trước và sau |
| 12–14 | Chấm SI-SDR, thời gian, thử nghe, báo cáo | Bảng, ghi chú thất bại, demo |

**Không làm ở bản MVP:** HT-Demucs, khử vang chuyên sâu, huấn luyện mạng crowd riêng, tách nhạc cụ đơn lẻ, hệ thống thời gian thực.

## 7. An toàn phương pháp luận

- Trước khi báo cáo thực nghiệm, thay toàn bộ demo oracle bằng **đầu ra thực tế** từ U-Net và BS-RoFormer.
- Simulated crowd có nhãn riêng, giữ vang như nhạc; crowd-only đoạn đầu của toy demo là giả thiết thuận lợi cho spectral mask và không luôn tồn tại ở concert thật.
- Không tự tạo số liệu thực nghiệm nếu chưa tải dữ liệu/chạy mô hình. Giữ nguyên kết quả âm/không cải thiện.
- Nếu checkpoint instrumental không được cung cấp hoặc có vấn đề giấy phép, đánh dấu **chưa chạy được** thay vì lấy residual âm thầm.

## 8. Chạy ma trận E0–E3 bằng đầu ra MÔ HÌNH THẬT

Sau khi đã có `unet_best.pt` (từ train trên dữ liệu phù hợp) và đã cài các checkpoint BS-RoFormer, chạy:

```bash
python -m concert_dsp.run_experiments --backend unet --unet-checkpoint outputs/train/unet_best.pt --scenes outputs/demo
python -m concert_dsp.run_experiments --backend bsroformer --scenes outputs/demo
```

Mỗi lệnh sẽ tách thực tế trên 4 mixture, giữ ref, giảm crowd riêng, ghi SI-SDR trước/sau và thời gian xử lý vào `outputs/real_experiments/<backend>_experiment_metrics.csv`. Đây mới là con đường chấm **model predictions**; đừng nhầm với `outputs/demo/crowd_ablation.csv` được tạo từ oracle proxy. Muốn chấm âm thanh nhạc thật, thay các `mixture.wav`, `vocals_ref.wav`, `instrumental_ref.wav` bằng concert mô phỏng từ **stem thật cùng hiệu ứng vang**, giữ cố định các điều kiện SNR/seed và bảo đảm căn chỉnh. **Không có nguồn tham chiếu** thì chỉ nghe so sánh, không dùng SI-SDR.

# Concert DSP — tách giọng hát và nhạc nền

Baseline hai tuần: U-Net nhỏ tự xây dựng so với **hai checkpoint BS-RoFormer pretrained**, rồi thử một bộ giảm crowd cố định. Không bao gồm MUSDB18-HQ, bản ghi crowd hay trọng số. [Notebook Colab](notebooks/Concert_DSP_Colab.ipynb) chứa các bước chạy trên GPU. Kết quả chỉ có ý nghĩa sau khi chạy trên dữ liệu được phép sử dụng; không dùng số demo làm kết quả model.

## Phương pháp

- U-Net: âm thanh stereo 44.100 Hz → STFT Hann tuần hoàn 2048, hop 512 → hai mask sigmoid độc lập trên biên độ → nhân với STFT phức mixture → iSTFT về đúng số mẫu. Mask không bị ép có tổng bằng 1. `instrumental` là một đầu ra học riêng, **không phải mixture trừ giọng**.
- Train: nhãn vocals là `vocals.wav`, instrumental = `bass.wav + drums.wav + other.wav`. Mixture là tổng của hai nhãn. Loss waveform L1; AdamW; validation theo bài, không dùng tập test. Chưa huấn luyện với crowd hay phòng vang, nên không kỳ vọng tự loại crowd hoàn toàn.
- BS-RoFormer: chạy **hai model một đích**: `bs_roformer_vocals_resurrection_unwa.ckpt` và `bs_roformer_instrumental_resurrection_unwa.ckpt`. [Registry upstream](https://github.com/nomadkaraoke/python-audio-separator/blob/main/audio_separator/models.json) ghép tương ứng với `config_bs_roformer_vocals_resurrection_unwa.yaml` và `config_bs_roformer_instrumental_resurrection_unwa.yaml`. `audio-separator` tải cả config và trọng số, dùng cấu hình gốc; mỗi lệnh chỉ lưu đích được học, không chọn stem phần dư. YAML của checkpoint instrumental gọi đích là `other`, nên adapter yêu cầu output `Other` và lưu lại thành `instrumental_raw.wav`. Xem giấy phép và nguồn gốc checkpoint trước khi sử dụng; không phân phối lại trọng số trong repo.
- Crowd mask: spectral subtraction đơn giản dựa vào 0,35 giây đầu; floor 0,20, strength 1,15. Không có bảo đảm giữ được giọng/crowd hát theo. Tất cả điều kiện và cả hai backend dùng cùng tham số.

## Cài đặt và kiểm thử

Python 3.10–3.12, `ffmpeg` trên PATH; GPU CUDA khuyến nghị. Dùng venv riêng và cài PyTorch CUDA phù hợp máy trước nếu cần.

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Chỉ cần cho BS-RoFormer; CPU extra cài ONNX runtime, model PyTorch vẫn dùng CUDA khi có.
pip install "audio-separator[cpu]==0.49.1" audioread
python -m pytest -q
python -m concert_dsp.run_demo --output outputs/demo
```

`run_demo` tạo âm thanh tổng hợp và `raw = reference + 0.5*crowd`: đây là oracle proxy để kiểm tra bộ lọc, **không phải** dự đoán của model và không dùng làm điểm tách nguồn. `stft_identity.json` kiểm tra mask=1. Không commit dữ liệu, audio, checkpoint hay kết quả phát sinh.

## Dữ liệu và train

Tải MUSDB18-HQ theo điều khoản của bộ dữ liệu, giải nén WAV stereo 44,1 kHz cùng độ dài:

```text
datasets/musdb18hq/
  train/<song>/{vocals,bass,drums,other}.wav
  test/<song>/{vocals,bass,drums,other}.wav
```

Các bài đầy đủ trong `train` được sắp xếp tên, lấy `--limit-songs` đầu nếu có, rồi tách 80/20 theo bài; lưu danh sách vào `split.json`. Mỗi bài dùng các crop cố định xác định bởi seed; validation không lấy crop từ bài train. Một phép thử lớn hơn cần nhiều bài/crop, nhiều epoch, theo dõi overfit. Bộ train yêu cầu ít nhất hai bài và kiểm tra tần số, số kênh, độ dài stem.

```bash
python -m concert_dsp.train --data-root datasets/musdb18hq --output outputs/train --epochs 5 --batch-size 2 --limit-songs 20
# --epochs là tổng số epoch, không phải số epoch bổ sung.
python -m concert_dsp.train --data-root datasets/musdb18hq --output outputs/train --epochs 10 --batch-size 2 --limit-songs 20 --resume outputs/train/unet_last.pt
python -m concert_dsp.infer_unet --checkpoint outputs/train/unet_best.pt --input example.wav --output-dir outputs/unet
python -m concert_dsp.infer_bsroformer --input example.wav --output-dir outputs/bsroformer
```

`unet_last.pt` chứa model, optimizer, epoch, best validation, lịch sử và cấu hình split; `unet_best.pt` theo validation L1 nhỏ nhất. Resume giữ nguyên data, seed và tham số train, tiếp tục dùng cùng thư mục output; phép xáo trộn được seed theo epoch. Chỉ nạp checkpoint đáng tin cậy. Inference U-Net dùng overlap-add; hai tệp `vocals_raw.wav`, `instrumental_raw.wav` là đầu ra độc lập. BS-RoFormer có thể tải hàng trăm MB mỗi checkpoint; `--dry-run` chỉ in lệnh, không kiểm tra trọng số hay chạy model.

## Cảnh concert và đánh giá

Dùng một bài **test chưa train/validation** và bản WAV crowd-only có quyền sử dụng, dài ít nhất `seconds + lead`. Không có crowd thật thì có thể chạy toy demo để thử code, nhưng không kết luận về concert.

```bash
python -m concert_dsp.prepare_scenes --song-dir "datasets/musdb18hq/test/TEN_BAI" --crowd crowd.wav --seconds 10 --offset 0 --output outputs/scenes
python -m concert_dsp.run_experiments --backend unet --unet-checkpoint outputs/train/unet_best.pt --scenes outputs/scenes --output-dir outputs/experiment
python -m concert_dsp.run_experiments --backend bsroformer --scenes outputs/scenes --output-dir outputs/experiment
```

Tất cả cảnh dùng cùng crop, cùng đáp ứng xung vang ba echo cho cả hai stem và crowd, cùng một hệ số chống clipping. Có 0,4 giây crowd-only đầu; ở điều kiện không crowd là im lặng. Đây là giả thiết thuận lợi, không mặc định đúng với concert thật. SNR được tính trên toàn cảnh bằng năng lượng `(vocals + instrumental) / crowd`; bốn điều kiện: không crowd, −5, 0, +5 dB. Các tham chiếu có cùng vang và độ dài với thành phần nhạc trong mixture. Offset, đường dẫn và SNR thực đo được lưu trong metadata.

CSV cho mỗi backend ghi hai nguồn × bốn điều kiện: SI-SDR stereo một hệ số chiếu chung trước và sau lọc, delta = sau − trước, thời gian tách và thời gian lọc từng nguồn. Mục tiêu im lặng cho SI-SDR NaN và cần được ghi rõ. Không chọn tham số lọc theo test; không bỏ delta âm. Nếu độ dài khác nhau chương trình dừng, không âm thầm cắt/đệm kết quả; cần kiểm tra thêm độ trễ và căn chỉnh khi dùng nguồn ngoài. Thời gian là wall-clock end-to-end gồm đọc/ghi và khởi tạo; BS chạy hai subprocess, lần đầu có cả tải model. Làm nóng cache, ghi phần cứng, phiên bản, thời lượng clip và phương pháp đo trước khi so sánh; không cộng `separation_seconds` hai lần theo hai hàng.

Chạy nhiều bài test và nhiều crowd độc lập, giữ cùng danh sách crop và điều kiện cho hai model, lưu mỗi bài vào một thư mục output riêng rồi tổng hợp trung bình/trung vị và phân bố theo nguồn; nghe các lỗi mất giọng, nhạc, tiếng kim loại. Không có reference thì không thể tính SI-SDR. `outputs/demo` trong repo là dữ liệu minh họa cũ, không phải kết quả đánh giá pretrained hoặc U-Net.

# Báo cáo kiểm chứng hiện tại — 06/12/2026

**Đã chạy được:** 5 pytest pass; STFT identity mask=1 với dữ liệu tổng hợp; 4 bộ scene SNR, thử spectral mask.

STFT identity: 176400 → 176400 mẫu; RMSE=2.6736279e-08; max abs=2.38418579e-07.

| Điều kiện | Stem | SI-SDR trước | Sau | Delta |
|---|---|---:|---:|---:|
| no_crowd | vocals | 118.623 | 118.578 | -0.046 |
| no_crowd | instrumental | 119.327 | 119.274 | -0.053 |
| snr_m5 | vocals | -2.357 | 2.531 | 4.888 |
| snr_m5 | instrumental | -1.689 | 3.297 | 4.986 |
| snr_p0 | vocals | 2.643 | 8.073 | 5.43 |
| snr_p0 | instrumental | 3.326 | 9.009 | 5.684 |
| snr_p5 | vocals | 7.642 | 13.348 | 5.706 |
| snr_p5 | instrumental | 8.334 | 14.37 | 6.036 |

**GIỚI HẠN:** dữ liệu toy tổng hợp; nguồn raw cho phép thử mask là `reference + 0.5*crowd`, KHÔNG PHẢI kết quả U-Net hay BS-RoFormer. Chưa train với MUSDB18-HQ, chưa tải pretrained BS-RoFormer và chưa chấm trên concert thật. Điểm cải thiện ở đây không dùng kết luận hiệu quả mô hình.

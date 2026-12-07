from pathlib import Path
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft as scipy_stft
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'docs';OUT.mkdir(exist_ok=True)
figure=OUT/'spectrogram_before_after.png'
import soundfile as sf
b,sr=sf.read(ROOT/'outputs/demo/snr_p0/vocals_raw.wav',always_2d=True)
a,_=sf.read(ROOT/'outputs/demo/snr_p0/vocals_clean.wav',always_2d=True)
fig,ax=plt.subplots(2,1,figsize=(10,5.5),sharex=True,sharey=True,layout='constrained')
for i,(wav,name) in enumerate([(b,'BEFORE | Synthetic reference + crowd leakage'),(a,'AFTER | Fixed spectral noise mask')]):
    f,t,z=scipy_stft(wav[:,0],sr,nperseg=2048,noverlap=1536,boundary=None)
    keep=f<=4000
    ax[i].pcolormesh(t,f[keep],20*np.log10(np.maximum(abs(z[keep]),1e-6)),vmin=-75,vmax=-20,shading='auto',cmap='viridis')
    ax[i].set_title(name,fontsize=11)
    ax[i].set_ylabel('Frequency (Hz)')
ax[-1].set_xlabel('Time (s)')
fig.suptitle('TOY DSP CONTROL - not an AI source-separation result',fontsize=12)
fig.savefig(figure,dpi=150);plt.close(fig)

with open(ROOT/'outputs/demo/crowd_ablation.csv',encoding='utf-8') as fh: rows=list(csv.DictReader(fh))
with open(ROOT/'outputs/demo/stft_identity.json',encoding='utf-8') as fh: stftcheck=json.load(fh)[0]

doc=Document(); sec=doc.sections[0];sec.top_margin=Inches(.67);sec.bottom_margin=Inches(.60);sec.left_margin=Inches(.83);sec.right_margin=Inches(.83)
styles=doc.styles; styles['Normal'].font.name='Aptos';styles['Normal'].font.size=Pt(9.4);styles['Normal'].font.color.rgb=RGBColor(35,49,64)
styles['Normal'].paragraph_format.space_after=Pt(6)
for sn,size,color in [('Title',21,RGBColor(13,49,76)),('Heading 1',13.5,RGBColor(13,49,76)),('Heading 2',10.5,RGBColor(21,88,131))]:
    styles[sn].font.name='Aptos Display';styles[sn].font.size=Pt(size);styles[sn].font.bold=True;styles[sn].font.color.rgb=color
    styles[sn].paragraph_format.space_before=Pt(10)
    styles[sn].paragraph_format.space_after=Pt(5)

h=sec.header.paragraphs[0];h.text='DSP501  |  CONCERT SOURCE SEPARATION  |  ENGINEERING STARTER';h.style='Caption';h.runs[0].font.color.rgb=RGBColor(21,88,131)
f=sec.footer.paragraphs[0];f.alignment=WD_ALIGN_PARAGRAPH.RIGHT
f.add_run('Bản kỹ thuật khởi động • 06/12/2026 • Không phải kết quả học sâu cuối kỳ')

def shade(cell,fill):
    tcPr=cell._tc.get_or_add_tcPr();sh=OxmlElement('w:shd');sh.set(qn('w:fill'),fill);tcPr.append(sh)
def tbl(headers,data,widths=None):
    t=doc.add_table(rows=1,cols=len(headers));t.style='Table Grid';t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for i,label in enumerate(headers):
        t.rows[0].cells[i].text=label;shade(t.rows[0].cells[i],'12334A')
        for run in t.rows[0].cells[i].paragraphs[0].runs:run.font.bold=True;run.font.color.rgb=RGBColor(255,255,255);run.font.size=Pt(8.3)
    for n,row in enumerate(data):
        cells=t.add_row().cells
        for i,value in enumerate(row):
            cells[i].text=str(value)
            cells[i].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if n%2==1:shade(cells[i],'EBF2F6')
            for run in cells[i].paragraphs[0].runs:run.font.size=Pt(8.3)
    doc.add_paragraph('')
    return t

def paragraph(text,bold_first=None):
    p=doc.add_paragraph()
    if bold_first and text.startswith(bold_first):p.add_run(bold_first).bold=True;p.add_run(text[len(bold_first):])
    else:p.add_run(text)
    return p

def bullet(text):doc.add_paragraph(text,style='List Bullet')

p=doc.add_paragraph();p.style='Title';p.add_run('KẾ HOẠCH TRIỂN KHAI & KIỂM CHỨNG BAN ĐẦU')
p=doc.add_paragraph('Tách giọng hát và nhạc nền từ bản thu concert trên spectrogram');p.style='Subtitle'
paragraph('Bản này được xây dựng theo góp ý của thầy Bảo, rút đề xuất 8 tuần xuống phạm vi triển khai thử nghiệm trong 2 tuần. Kèm bộ mã nguồn Python có thể chạy kiểm thử và tệp âm thanh mô phỏng.')

doc.add_heading('1. Phạm vi đã chốt',level=1)
tbl(['Nội dung','Chốt thực hiện'],[
    ('Hai đầu ra','vocals.wav (giọng hát) và instrumental.wav (nhạc nền).'),
    ('U-Net nhỏ tự triển khai','44.100 Hz; Hann 2048; hop 512; hai mask độc lập; pha bản trộn.'),
    ('BS-RoFormer đối chiếu','Hai checkpoint chuyên biệt vocals/instrumental, giữ nguyên DSP & cấu hình checkpoint.'),
    ('Giảm tiếng khán giả','Mask phổ cố định; kiểm tra trước/sau trên cùng bộ tách nguồn.'),
    ('Không làm trong MVP','HT-Demucs; tách từng nhạc cụ; crowd NN riêng; real-time.')])
paragraph('Quy tắc quan trọng: không dùng instrumental = mixture − vocals làm mặc định khi bản trộn có crowd. Với U-Net học mask của cả hai nguồn; BS-RoFormer dùng trọng số chuyên biệt cho nhạc nền.')

doc.add_heading('2. Kiến trúc thực thi',level=1)
paragraph('Đầu vào WAV stereo → tiền xử lý → STFT → [U-Net nhỏ | BS-RoFormer] → ước lượng hai nguồn → iSTFT → bản thô → mask giảm crowd tùy chọn → bản sạch → SI-SDR / ΔSI-SDR / thời gian.')
paragraph('Các mô hình chạy độc lập. Mô hình U-Net tự viết bởi nhóm; nhánh BS-RoFormer dùng audio-separator và checkpoint có sẵn. Đường giảm crowd luôn có lựa chọn tắt để đo tác động riêng, tránh thay đổi cả bộ tách nguồn trong cùng một phép so sánh.')

doc.add_heading('3. Kết quả chạy kiểm chứng ngay trong bản starter',level=1)
paragraph(f"Mask = 1, tín hiệu mô phỏng 4 giây/2 kênh, {stftcheck['samples_in']:,} mẫu/kênh: RMSE = {stftcheck['rmse']:.3e}; sai số cực đại = {stftcheck['max_abs_error']:.3e}; chiều dài đầu vào/ra = {stftcheck['samples_in']}/{stftcheck['samples_out']} mẫu.")
paragraph('Bộ 5 kiểm thử tự động đã chạy đạt: identity STFT–iSTFT, mức SNR mô phỏng, tính hợp lệ mask, U-Net shape/backprop, tính chất bất biến thang đo SI-SDR. Bộ đọc MUSDB cũng đã được kiểm tra với dữ liệu giả lập tối giản (chưa train thực tế).')

doc.add_page_break()
doc.add_heading('4. Thí nghiệm crowd – số liệu kiểm thử kỹ thuật',level=1)
paragraph('Dữ liệu dưới đây là toy simulation: “raw stem” = nguồn tham chiếu + 0,5 × crowd, hoàn toàn KHÔNG phải dự đoán U-Net hoặc BS-RoFormer. Chỉ dùng để kiểm tra pipeline mask và công thức SI-SDR; không kết luận hiệu quả tách nguồn concert từ bảng này.')
mapnames={'no_crowd':'Không crowd','snr_m5':'−5 dB','snr_p0':'0 dB','snr_p5':'+5 dB'}
tbl(['Điều kiện','Nguồn','Trước (dB)','Sau (dB)','ΔSI-SDR'],[(mapnames[r['condition']], 'Vocals' if r['source']=='vocals' else 'Nhạc nền',r['si_sdr_before_db'],r['si_sdr_after_db'],r['delta_db']) for r in rows])
paragraph('Các giá trị ~119 dB ở điều kiện không crowd là mức so khớp gần tuyệt đối do dữ liệu oracle tự tạo; không được coi là năng lực của mô hình. Không crowd xuất hiện Δ âm rất nhỏ, phản ánh mặt nạ có thể làm mất một phần tín hiệu sạch. Mốc +1 dB chỉ dùng làm mục tiêu cho thử nghiệm với model thật.')

doc.add_picture(str(figure),width=Inches(6.5))
p=doc.add_paragraph('Hình: phổ nguồn vocals tổng hợp lẫn crowd ở SNR 0 dB trước và sau mask; đây là mô phỏng riêng bước DSP, không phải đầu ra của mô hình học sâu.');p.style='Caption'

doc.add_page_break()
doc.add_heading('5. Ma trận thực nghiệm sẽ chạy với model thật',level=1)
tbl(['Mã','Bộ tách','Crowd mask','Điều kiện kiểm thử'],[
    ('E0','U-Net','Tắt','Không, −5, 0, +5 dB'),('E1','BS-RoFormer','Tắt','Không, −5, 0, +5 dB'),
    ('E2','U-Net','Bật','Không, −5, 0, +5 dB'),('E3','BS-RoFormer','Bật','Không, −5, 0, +5 dB')])
paragraph('Mỗi phép đo phải đi kèm hai nguồn âm thanh có nguồn tham chiếu, đồng bộ sample rate / độ dài / độ trễ, cùng hiệu ứng phòng vang. Thống kê SI-SDR từng nguồn, ΔSI-SDR sau–trước crowd mask và thời gian chạy trên cùng phần cứng. Concert thật không có reference chỉ được thử nghe so sánh theo cặp, không gán SI-SDR như đo đạc thật.')

doc.add_heading('6. Tiến độ 14 ngày và tiêu chí bàn giao',level=1)
tbl(['Ngày','Ưu tiên','Tiêu chí nghiệm thu'],[
    ('1–3','STFT–iSTFT, dữ liệu, cấu hình','Sai số mask=1, độ dài đúng, WAV mô phỏng'),
    ('4–7','Train U-Net nhỏ','Lưu checkpoint và 2 đầu ra từ model thật'),
    ('8–9','BS-RoFormer + 4 mức SNR','WAV mô hình và nguồn tham chiếu'),
    ('10–11','Mask giảm crowd và đối chứng','Các cặp WAV trước–sau, gồm không crowd'),
    ('12–14','Chấm điểm, nghe, báo cáo','Bảng SI-SDR, thời gian, ghi chú lỗi, demo')])

doc.add_heading('7. Những phần CHƯA hoàn thành và cần làm tiếp',level=1)
for s in [
 'Chưa có dữ liệu MUSDB18-HQ tại môi trường tạo bộ starter nên chưa huấn luyện ra checkpoint U-Net thực.',
 'Chưa tải trọng số BS-RoFormer (dung lượng lớn), chưa chạy suy luận thật và chưa xác minh giấy phép checkpoint cụ thể.',
 'Chưa có clip concert thật có quyền sử dụng để thử nghe; chưa được phép công bố chất lượng thực nghiệm.',
 'Cần hoàn thiện bộ dữ liệu concert mô phỏng từ stem nhạc thật và crowd thực, đồng thời đưa cùng hiệu ứng vang vào nguồn tham chiếu.',
 'Cần chọn cùng một thiết bị đo thời gian và ghi rõ preprocessing/output policy của từng checkpoint.'
]:bullet(s)

doc.add_heading('8. Nguồn tham khảo / tái lập',level=1)
paragraph('Đề cương nhóm: Proposal_Tach_Am_Thanh_Concert_Spectrogram.docx (v2.0); phản hồi của thầy Bảo cung cấp ngày 06/12/2026.')
paragraph('Source repo: https://github.com/qiuqiangkong/music_source_separation')
paragraph('Checkpoint registry & CLI: https://github.com/nomadkaraoke/python-audio-separator')
paragraph('Tên checkpoint đề xuất: bs_roformer_vocals_resurrection_unwa.ckpt và bs_roformer_instrumental_resurrection_unwa.ckpt. Việc chạy cần kiểm tra cấu hình, quyền sử dụng và dung lượng tải.')

p=OUT/'Bao_cao_khoi_dong_Concert_DSP.docx';doc.save(p)
print(p)

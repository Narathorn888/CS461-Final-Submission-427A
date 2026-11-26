# CS461 Final Project — คู่มือสารบัญโฟลเดอร์ส่งงาน (Submission Guide)

**ชื่อโครงงาน:** ระบบวิเคราะห์ความรู้สึกและจำแนกประเด็นปัญหาบริการลูกค้าจากข้อความรีวิวภาษาไทยด้วยโครงข่ายประสาทเทียมเชิงลึกแบบผสมผสาน (*ThaiSentiFusionNet*)  
**รายวิชา:** CS461 Neural Networks and Deep Learning (Section: **427A**, ภาคการศึกษาที่ 1/2569)  
**เสนอ:** อ.นริชา ชัยวงค์  
**คณะผู้จัดทำ:**
1. นราทร ศุภสุวรณพงษ์ (`1660704568`)
2. วิษณุ เดวี (`1660704048`)
3. ณัฏฐกิตติ์ สุทธิเกษมคุณ (`1660702562`)
4. นฤเบศ จีนล้ำเลิศ (`1660703750`)

---

## 📁 โครงสร้างไฟล์ภายในโฟลเดอร์ส่งงานนี้

โฟลเดอร์นี้ถูกจัดระเบียบแบ่งออกเป็น **2 หมวดหลัก** เพื่อให้ง่ายต่อการตรวจให้คะแนนและทดลองรันโปรแกรม:

### 1. `01_Report_and_Presentation/` — เอกสารรายงานและสื่อนำเสนอ
- `CS461_Final_Report.docx` — **เล่มรายงานฉบับสมบูรณ์ (Word แก้ไขได้)** ครบทั้ง 7 บท, สมการ, ตารางพารามิเตอร์ (4,478,403 ค่า), Ablation Study, Error Analysis และภาคผนวก *(แนะนำให้ Export เป็น `.pdf` เพิ่มเติมหากระบบส่งงานต้องการไฟล์รายงานแบบ PDF)*
- `CS461_Animated_Slides.html` — สไลด์นำเสนอแบบมีแอนิเมชัน 11 หน้า (เปิดผ่านเว็บเบราว์เซอร์ Chrome / Safari ได้ทันที)
- `Thai Sentiment Analysis.pdf` — สไลด์นำเสนอฉบับ PDF (11 หน้า)

---

### 2. `02_Source_Code/` — ซอร์สโค้ด ชุดข้อมูล และโมเดลทั้งหมด
- **`app.py`** — เว็บแอปพลิเคชัน **Streamlit CRM Dashboard** (รองรับอัปโหลด `.csv/.xlsx/.txt`, ชุดสาธิต 240 ข้อความ, แยกประโยคก่ำกึ่ง `จุดที่ชม`/`จุดที่ติ`, วิเคราะห์แยกแพลตฟอร์ม, โหมด Light/Dark)
- **`src/`** — โมดูลแกนหลักของระบบภาษาไทยและ CRM:
  - `src/preprocessor.py` — ทำความสะอาดข้อความ, ตัดคำ `PyThaiNLP newmm` + `CUSTOM_DICT` ศัพท์ Gen Z, คำปฏิเสธซ้อนความหมายบวก (`ไม่จกตา`) และการหั่นอนุประโยคขัดแย้ง
  - `src/model.py` — Pipeline โมเดล ML พื้นฐาน 4 อัลกอริทึม และตรรกะวิเคราะห์ระดับแอปพลิเคชัน (`analyze_comment`, `analyze_batch`)
  - `src/issue_classifier.py` — จำแนกหมวดปัญหา CRM (ขนส่ง / คุณภาพสินค้า / แอดมิน / ราคา-คืนเงิน / ทั่วไป) และจัดระดับความเร่งด่วน 5 ระดับ
  - `src/data_loader.py` — โหลดชุดข้อมูล Wisesight และชุดข้อมูลสาธิต E-Commerce
- **`cs461_submission/`** — **ส่วนงานวิจัย Deep Learning ด้วย PyTorch (`ThaiSentiFusionNet`)**:
  - `train_dl_experiments.py` — โค้ดนิยามสถาปัตยกรรมและฝึกสอนโมเดล PyTorch ทั้ง 4 ตัว (`TextCNN`, `BiLSTM+Attention`, `Subword-Lexical Residual MLP`, และ **`ThaiSentiFusionNet`**) พร้อมเปรียบเทียบกับ Classical ML ครบ 8 โมเดลแบบไร้ Data Leakage
  - `generate_charts.py` — สคริปต์สร้างกราฟวิชาการความละเอียด 300 DPI ทั้งหมดที่ใช้ในเล่มรายงาน
  - `build_animated_slides.py` — สคริปต์สร้างไฟล์สไลด์นำเสนอ `CS461_Animated_Slides.html` จากผลลัพธ์จริงใน `experiment_results.json` และรูปกราฟใน `figures/`
  - `results/thai_senti_fusion_net.pt` — ไฟล์น้ำหนักโมเดล PyTorch `ThaiSentiFusionNet` (Best Checkpoint, 4,478,403 พารามิเตอร์)
  - `results/experiment_results.json` — บันทึกผลลัพธ์การทดลองจริงทั้งหมด (Loss/F1 ราย Epoch, Confusion Matrix, ค่า Gate `g`, Attention Weights และ Error Analysis)
  - `figures/` — รูปแผนภาพสถาปัตยกรรมและกราฟผลการทดลองทั้งหมด (9 ไฟล์)
- **`data/`** — ชุดข้อมูลมาตรฐาน `Wisesight Sentiment Corpus` (`wisesight_train.csv` 23,545 แถว, `wisesight_test.csv` 2,617 แถว พร้อมไฟล์ดิบ `.txt`) และชุดสาธิต E-Commerce 240 ข้อความ (`sample_customer_reviews.csv`)
- **`models/`** — โมเดล Baseline (`baseline_model.pkl`) และสถิติ (`evaluation_results.json`) สำหรับหน้าเว็บ Streamlit
- **`scripts/`** — สคริปต์เตรียมข้อมูล (`prepare_data.py`) และฝึกโมเดล Baseline (`train.py`)
- **`requirements.txt`, `run.sh` & `.streamlit/config.toml`** — รายการไลบรารี, สคริปต์รันโปรแกรมแบบพร้อมใช้งาน และค่าตั้งต้นธีม Streamlit

---

## 🚀 วิธีรันทดสอบโปรแกรมอย่างรวดเร็ว

เปิด Terminal แล้วเข้าไปที่โฟลเดอร์ `02_Source_Code`:

```bash
cd 02_Source_Code
pip install -r requirements.txt
./run.sh
# หรือรันตรงด้วย: streamlit run app.py
```

- เปิดเบราว์เซอร์ที่ `http://localhost:8501`
- หากต้องการรันฝึกสอนและประเมินผลโมเดล Deep Learning (`ThaiSentiFusionNet`) ใหม่ทั้งหมด:
  ```bash
  python3 cs461_submission/train_dl_experiments.py
  python3 cs461_submission/generate_charts.py
  ```

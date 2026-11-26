# Thai Customer Review Sentiment & Issue Classification (ThaiSentiFusionNet + Streamlit CRM)
**ระบบวิเคราะห์ความรู้สึกและจำแนกประเด็นปัญหาบริการลูกค้าจากข้อความรีวิวภาษาไทยด้วยโครงข่ายประสาทเทียมเชิงลึกแบบผสมผสาน**

> **รายวิชา:** CS461 Neural Networks and Deep Learning (Section 427A, ภาคการศึกษาที่ 1/2569)  
> **เสนอ:** อ.นริชา ชัยวงค์  
> **คณะผู้จัดทำ:**
> - นราทร ศุภสุวรณพงษ์ (1660704568)
> - วิษณุ เดวี (1660704048)
> - ณัฏฐกิตติ์ สุทธิเกษมคุณ (1660702562)
> - นฤเบศ จีนล้ำเลิศ (1660703750)

---

## 📌 โครงสร้างซอร์สโค้ด (Source Code Structure)

```
02_Source_Code/
├── app.py                              # เว็บแอปพลิเคชัน Streamlit CRM Dashboard (Full-Screen, Light/Dark Mode)
├── requirements.txt                    # รายการไลบรารีทั้งหมด (Streamlit + PyTorch + Thai NLP)
├── run.sh                              # สคริปต์รันเว็บแอปพลิเคชัน
├── src/                                # โมดูลแกนหลักของระบบ NLP & CRM
│   ├── preprocessor.py                 # ล้างข้อความ, ตัดคำ PyThaiNLP newmm + Gen Z Dict, แยกอนุประโยคขัดแย้ง
│   ├── model.py                        # Pipeline ML 4 โมเดล + ชั้น CRM Hybrid (Mixed Sentiment & Negated Idioms)
│   ├── issue_classifier.py             # จำแนกหมวดปัญหา CRM และระดับความเร่งด่วน 5 ระดับ
│   └── data_loader.py                  # โหลดชุดข้อมูล Wisesight และชุดข้อมูลสาธิต 240 รีวิว
├── cs461_submission/                   # งานวิจัย Deep Learning ด้วย PyTorch
│   ├── train_dl_experiments.py         # นิยามและฝึกสอน ThaiSentiFusionNet + เปรียบเทียบครบ 8 โมเดล
│   ├── generate_charts.py              # สคริปต์สร้างกราฟผลการทดลอง 300 DPI
│   ├── results/
│   │   ├── thai_senti_fusion_net.pt    # น้ำหนักโมเดล ThaiSentiFusionNet (4,478,403 พารามิเตอร์)
│   │   └── experiment_results.json     # ผลลัพธ์การทดลอง Attention, Gate g และ Error Analysis
│   └── figures/                        # กราฟและแผนภาพสถาปัตยกรรมประกอบรายงาน
├── data/                               # ชุดข้อมูล Wisesight (26,162 ข้อความ) & ชุดสาธิต E-Commerce (240 ข้อความ)
├── models/                             # โมเดล Baseline สำหรับเชื่อมต่อเว็บแอป Streamlit
└── scripts/                            # สคริปต์แปลงข้อมูล Wisesight และเทรนโมเดล Baseline
```

---

## 🚀 วิธีการติดตั้งและรันโปรแกรม

### 1. ติดตั้งไลบรารี
```bash
pip install -r requirements.txt
```

### 2. รันเว็บแอปพลิเคชัน Streamlit CRM Dashboard
```bash
streamlit run app.py
```
เปิดเบราว์เซอร์ที่ `http://localhost:8501`

### 3. รันการทดลองโมเดล Deep Learning (`ThaiSentiFusionNet` และโมเดลเปรียบเทียบรวม 8 โมเดล)
```bash
python3 cs461_submission/train_dl_experiments.py
python3 cs461_submission/generate_charts.py
```

---

## 📊 สรุปผลการทดลองสำคัญบน Official Wisesight Test Set (2,617 ข้อความ)

- **ThaiSentiFusionNet (Proposed PyTorch DL):** Val Macro F1 = `0.6866` (Val Acc `73.47%`) | Test Acc = `71.53%`, Test Macro F1 = `0.6703`
- **TextCNN (PyTorch DL):** Test Acc = `71.88%`, Test Macro F1 = `0.6754`
- **BiLSTM + Additive Attention (PyTorch DL):** Test Acc = `70.42%`, Test Macro F1 = `0.6680`, Negative Recall = `80.53%`
- **Subword-Lexical Residual MLP (Ablation):** Test Acc = `72.56%`, Test Macro F1 = `0.6749`
- **Baseline Logistic Regression (Balanced):** Test Acc = `68.70%`, Test Macro F1 = `0.6636`

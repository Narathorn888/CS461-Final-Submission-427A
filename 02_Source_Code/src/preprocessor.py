import os
import re
from collections import Counter

# Ensure PyThaiNLP uses local folder inside the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHAINLP_DIR = os.path.join(BASE_DIR, ".pythainlp-data")
os.makedirs(PYTHAINLP_DIR, exist_ok=True)
os.environ["PYTHAINLP_DATA_DIR"] = PYTHAINLP_DIR

from pythainlp.tokenize import word_tokenize
from pythainlp.corpus import thai_stopwords, thai_words
from pythainlp.util import dict_trie

THAI_STOPWORDS = set(thai_stopwords())
EXTRA_FILLER_WORDS = {
    "ครับ", "ค่ะ", "คะ", "นะ", "นะคะ", "นะครับ", "เลย", "มาก", "มากๆ",
    "จ้า", "ค่า", "จ้ะ", "อัน", "นี้", "นั้น", "มัน", "ก็", "ได้", "ให้",
    "มา", "ไป", "แล้ว", "อยู่", "เป็น", "มี", "ไม่", "ๆ", "ที่", "กับ",
    "ของ", "แต่", "และ", "หรือ", "เพราะ", "ถ้า", "ยัง", "จะ", "ว่า",
    "คือ", "แบบ", "ดู", "ใช้", "ลอง", "ซื้อ", "ร้าน", "สินค้า",
}

GENZ_ECOMMERCE_WORDS = {
    "แพคของ", "แพ็คของ", "ส่งช้า", "ส่งไว", "ถึงไว", "ตรงปก", "ไม่ตรงปก", "ไม่จกตา",
    "จึ้ง", "จึ้งใจ", "ต๊าช", "ปัง", "ปังปุริเย่", "บ้ง", "จกตา", "ช็อตฟีล",
    "ดองแชท", "ดองของ", "ของแทร่", "เต็มสิบไม่หัก", "อวยยศ", "เกินต้าน",
    "เกิ๊น", "เว่อร์", "เริ่ด", "เริส", "ฉ่ำ", "สับ", "ตัวแม่", "ตัวมัม", "ตัวพ่อ",
    "ทำถึง", "ลักชู", "ของมันต้องมี", "นอย", "นอยอ่า", "แกง", "วีน", "ตุย", "ตุยเย่", "ตุ่ย", "ตุ่ยดุ๋ย", "ตุ๋ยดุ้ย", "มิจ",
    "ตอบช้า", "ตอบไว", "กล่องบุบ", "มุมบุบ", "หักดาว", "หักคะแนน", "งานหยาบ",
    "สีเพี้ยน", "คุ้มเกิ๊น", "แพงเกิ๊น", "โค้ดส่งฟรี", "แฟลชเซล", "ดีมาก", "แย่มาก",
    "ไม่ไหว", "ไม่คุ้ม", "ไม่โอเค", "ติดตรง", "เสียดาย", "ซิปแตก", "ผ้าบาง",
    "แบตหมดไว", "สายสั้น", "กลิ่นแรง", "ด้ายหลุด", "ประกอบยาก", "ตัดเงินช้า",
    "โดนเท", "รอคืนเงิน", "ไม่มีปัญหา", "ไม่มีตำหนิ", "ไม่ผิดหวัง", "ไม่ช้าไม่เร็ว",
}

# Remove fused "ดีแต่" so "แพคของดีแต่..." splits cleanly into "ดี | แต่ | ..."
_BASE_WORDS = set(thai_words())
_BASE_WORDS.discard("ดีแต่")
CUSTOM_DICT = dict_trie(_BASE_WORDS | GENZ_ECOMMERCE_WORDS)

# Idioms/compounds that must be masked BEFORE short-token scanning so they don't trigger false "ดี" or "ช้า"
NEUTRAL_PROTECTED_PHRASES = {
    "ไม่ช้าไม่เร็ว", "อยู่ดีๆ", "อยู่ดีดี", "นิดเดียว", "นิดนึง", "ดีไซน์", "พอดี",
    "ดูดีๆ", "เรียบร้อยดี", "อย่างดี", "ข้อดี", "ข้อเสีย", "ยังไม่ได้ลอง",
    "ยังไม่ได้แกะ", "ยังไม่รู้", "ยังบอกไม่ได้", "รอดูผล", "กำลังจะหมด", "วันหมดอายุ", "แก้มตุ่ย",
}

# Negated negative phrases that actually express POSITIVE sentiment
POS_NEGATED_IDIOMS = {
    "ตรงปกไม่จกตา", "ไม่จกตา", "ไม่มีตำหนิ", "ไม่มีบุบ", "ไม่บุบ", "ไม่มีปัญหา",
    "ไม่มีอะไรเสียหาย", "ไม่เสียหาย", "ไม่ผิดหวัง", "ไม่มีรอย", "ไม่มีด้ายหลุด",
    "ไม่หัก", "ไม่เหนียวเหนอะหนะ", "ไม่เหนียว", "ไม่ระคายเคือง", "ไม่หวานเลี่ยน",
    "ไม่เลี่ยน", "ไม่แพ้", "ไม่มีรั่วซึม", "ไม่รั่วซึม", "ไม่รั่ว", "ไม่ซึม",
    "ไม่มีละลาย", "ยังไม่ละลาย", "ไม่ละลาย", "ไม่แพง", "ไม่โกง", "ไม่ขาด",
}

NEUTRAL_INQUIRY_CUES = {
    "สอบถามหน่อย", "สอบถามครับ", "สอบถามค่ะ", "สอบถามเพิ่มเติม", "ขอทราบ",
    "ได้ไหมครับ", "ได้ไหมคะ", "ทันรอบส่ง", "ยังไม่ได้ลอง", "ยังไม่ได้แกะ",
    "รอดูผล", "ยังไม่รู้ว่า", "ยังบอกไม่ได้", "จัดส่งตามเวลาปกติ", "สภาพปกติ",
    "ไม่มีอะไรเสียหาย", "e-tax", "ใบกำกับภาษี", "รอขนส่งมาส่ง", "รอลองใช้",
    "เรียบร้อยดี", "กำลังจะหมด", "กำลังอัปเดต", "รอตรวจสอบ", "รอจัดส่ง", "รอแอดมิน",
}

GENZ_POS_LEXICON = {
    "เต็มสิบไม่หัก", "ของมันต้องมี", "ปังปุริเย่", "ประทับใจ", "แพคของดี", "แพ็คของดี",
    "แพ็คกันกระแทกดี", "คุณภาพดี", "บริการดี", "เกินต้าน", "คุ้มเกิ๊น", "ของแทร่",
    "อวยยศ", "ตรงปก", "ส่งไว", "ถึงไว", "ตอบไว", "ตอบเร็ว", "คุ้มค่า", "แนะนำ",
    "จึ้งใจ", "จึ้ง", "ต๊าช", "เริ่ด", "เริส", "ปัง", "ฉ่ำ", "ตัวแม่", "ตัวมัม",
    "ตัวพ่อ", "ทำถึง", "ลักชู", "ดีงาม", "ดีเยี่ยม", "ดีมาก", "เยี่ยม", "น่ารัก",
    "แน่นหนา", "ลื่นไหล", "อร่อย", "หอมละมุน", "คมชัด", "แข็งแรง", "คุ้ม", "ดี",
}

GENZ_NEG_LEXICON = {
    "ใช้งานไม่ได้", "ใช้ไม่ได้", "ไม่รับผิดชอบ", "ไม่ค่อยตรงปก", "ไม่ตรงปก", "ไม่ตรงรุ่น", "ไม่ตรงสเปก",
    "เสียความรู้สึก", "ช็อตฟีล", "ไม่ประทับใจ", "ไม่แนะนำ", "หักคะแนน", "กล่องบุบ",
    "มุมบุบ", "ยับเยิน", "ดูไม่ได้", "สีเพี้ยน", "งานหยาบ", "แพงเกิ๊น", "ช้าเกิ๊น",
    "นอยอ่า", "ดองแชท", "ดองของ", "ไม่คุ้ม", "ไม่โอเค", "ไม่สุภาพ", "ไม่ไหว", "ไม่ดี",
    "ไม่แจ้งล่วงหน้า", "อ่านไม่ตอบ", "ไม่ตอบ", "ยังเงียบ", "ไม่ยอม", "ส่งช้า", "ตอบช้า",
    "หักดาว", "แย่มาก", "จกตา", "บ้ง", "แกง", "วีน", "ตุย", "ตุยเย่", "ตุ่ย", "ตุ่ยดุ๋ย", "ตุ๋ยดุ้ย", "นอย", "มิจ", "โกง",
    "หลอกลวง", "อันตราย", "พัง", "ชำรุด", "เสียหาย", "แย่", "ช้า", "ห่วย", "ก๊อป",
    "ปลอม", "ของปลอม", "ซิปแตก", "ผ้าบาง", "ด้ายหลุด", "หลุดลุ่ย", "พื้นหลุด", "กาวเสื่อม",
    "แบตหมดไว", "สายสั้น", "กลิ่นแรง", "กลิ่นเหม็น", "กลิ่นฉุน", "แอบฉุน", "ประกอบยาก",
    "ไม่มีภาษาไทย", "กดติดขัด", "บีบหู", "บีบนิ้ว", "ตัดเงินช้า", "โดนเท", "โยนกล่อง",
    "โยนพัสดุ", "โยน", "รอยแกะ", "รอยถลอก", "รอคืนเงิน", "ละลาย", "ขึ้นรา", "รั่วซึม",
    "หมดอายุ", "ขาดหาย", "ผิดสี", "ผิดไซส์", "ส่งผิด", "แอบบวก", "ไม่ซื่อสัตย์",
    "หยาบ", "บอบบาง", "แตกกระจาย", "เลอะหมด", "หกเลอะเทอะ", "ร้อนไว", "เสียงก้อง",
    "เสียงมอเตอร์ดัง", "สั้นไป", "ถุงขาด", "ขนมแตก", "ส่งให้ช้า", "ไม่มีหัวปลั๊ก",
    "ไม่มีกันกระแทก", "ฝาปิดหลวม", "เปิดกระปุกยาก", "ยังไม่ค่อยอยู่", "หนักเวลาพกพา",
    "ขนาดเล็กไป", "เป็นรอยนิ้วมือ", "สรุปออเดอร์ผิด", "หน้าแคบ", "บาง", "แพง",
}

CONTRAST_SPLIT_RE = re.compile(
    r"(?<!ตั้ง)(?:แต่ว่า|แต่อย่างอื่น|ติดตรงที่|ติดตรง|ติดแค่|เสียดายที่|เสียดาย|ยกเว้น|เพียงแต่|ข้อเสียคือ|หักดาวตรง|หักคะแนนตรง|ทว่า|แต่)"
)

def clean_text(text: str) -> str:
    """
    Cleans Thai review text:
    - Removes URLs
    - Normalizes multiple spaces
    - Removes non-Thai/English/number/basic punctuation characters
    """
    if not isinstance(text, str):
        return ""
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove unwanted special characters, keeping Thai, English, digits, spaces
    text = re.sub(r'[^\w\sก-๙]', ' ', text)
    # Normalize multiple whitespace characters
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_thai(text: str, remove_stop: bool = False) -> list:
    """
    Tokenizes Thai text using PyThaiNLP newmm engine with E-Commerce & Gen Z custom dict.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []
    tokens = word_tokenize(cleaned, engine="newmm", custom_dict=CUSTOM_DICT, keep_whitespace=False)
    if remove_stop:
        tokens = [t for t in tokens if t not in THAI_STOPWORDS and len(t) > 1]
    return tokens


def split_contrast_clauses(text: str) -> list:
    """
    Splits a Thai comment on contrast connectors (e.g., แต่, ติดตรง, เสียดาย)
    to analyze positive vs negative parts separately.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    # Preserve 'เต็มสิบไม่หัก' / non-contrast phrasing cleanly while splitting on contrast markers
    raw_parts = CONTRAST_SPLIT_RE.split(text)
    clauses = []
    for part in raw_parts:
        cleaned_part = re.sub(r'^[\s,.\-–—!?:;()"\']+|[\s,.\-–—!?:;()"\']+$', "", part).strip()
        if len(cleaned_part) >= 2:
            clauses.append(cleaned_part)
    return clauses

def preprocess_for_display(text: str) -> dict:
    """
    Returns step-by-step preprocessing artifacts for explainability in UI.
    """
    cleaned = clean_text(text)
    tokens = tokenize_thai(cleaned, remove_stop=False)
    return {
        "original_text": text,
        "cleaned_text": cleaned,
        "tokens": tokens,
        "token_count": len(tokens),
        "tokenized_display": " | ".join(tokens)
    }


def extract_top_keywords(texts, top_n: int = 10) -> list:
    """
    Extracts top meaningful Thai/English keywords from a list of comments
    for dashboard summarization.
    Returns list of (keyword, count) tuples.
    """
    counter = Counter()
    all_stop = THAI_STOPWORDS | EXTRA_FILLER_WORDS
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            continue
        tokens = tokenize_thai(text, remove_stop=False)
        for tok in tokens:
            t = tok.strip().lower()
            if len(t) <= 1 or t.isdigit() or t in all_stop:
                continue
            counter[t] += 1
    return counter.most_common(top_n)


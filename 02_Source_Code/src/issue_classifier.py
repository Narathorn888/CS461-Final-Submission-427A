import re

# Domain keywords for E-Commerce CRM Issue Classification (incl. Gen Z & modern slang)
ISSUE_CATEGORIES = {
    "การจัดส่งและขนส่ง (Delivery & Logistics)": [
        "ส่งช้า", "ส่งไว", "ถึงไว", "ขนส่ง", "พัสดุ", "Kerry", "Flash", "J&T", "DHL",
        "ไปรษณีย์", "ถึงช้า", "กล่องบุบ", "มุมบุบ", "แตกหัก", "โยน", "ส่งผิด", "พนักงานส่ง",
        "ไรเดอร์", "แพค", "แพ็ค", "แพคของ", "แพ็คของ", "กันกระแทก", "ดองของ", "ช้าเกิ๊น",
        "รถเย็น", "ละลาย", "เลขพัสดุ", "จัดส่ง",
    ],
    "คุณภาพสินค้าและความถูกต้อง (Product Quality)": [
        "พัง", "ชำรุด", "เสียหาย", "ใช้ไม่ได้", "ใช้งานไม่ได้", "ของปลอม", "ไม่ตรงปก", "ตรงปก",
        "หมดอายุ", "คุณภาพ", "บอบบาง", "ขาด", "ของแท้", "เกรดดี", "มีรอย", "ของไม่ครบ",
        "ผิดสี", "ผิดไซส์", "จกตา", "บ้ง", "จึ้ง", "ของแทร่", "ก๊อป", "งานหยาบ", "สีเพี้ยน",
        "ตุย", "เริ่ด", "ต๊าช", "ปัง", "ซิปแตก", "ผ้าบาง", "ด้ายหลุด", "แบต", "สายชาร์จ",
        "รั่ว", "ซึม", "ขึ้นรา", "ประกอบยาก", "กลิ่น",
    ],
    "การบริการและการติดต่อแอดมิน (Customer Support)": [
        "แอดมิน", "ติดต่อ", "ตอบช้า", "ไม่ตอบ", "พนักงาน", "บริการ", "พูดจา",
        "ไม่รับผิดชอบ", "ศูนย์บริการ", "ดองแชท", "ตอบไว", "ตอบเร็ว", "วีน", "เทออเดอร์",
        "โดนเท", "แกง", "เหวี่ยง", "ช็อตฟีล", "ใส่ใจ", "สุภาพ", "เคลม", "คู่มือ",
    ],
    "ราคา คูปอง และการคืนเงิน (Pricing & Refund)": [
        "แพง", "คุ้ม", "คุ้มค่า", "คุ้มเกิ๊น", "แพงเกิ๊น", "ราคา", "โค้ด", "คูปอง", "คืนเงิน",
        "ยกเลิก", "ค่าส่ง", "แพงเกิน", "ใบเสร็จ", "ยอดเงิน", "หักเงิน", "เงินคืน", "จ่ายเงิน",
        "มิจ", "โกง", "ส่วนลด", "แฟลชเซล", "โค้ดส่งฟรี", "เต็มสิบไม่หัก", "ตัดเงิน", "e-Tax",
        "ใบกำกับภาษี", "COD", "ปลายทาง",
    ]
}


def _match_categories(text_lower: str) -> tuple:
    score_dict = {}
    matched_words_dict = {}
    for category, keywords in ISSUE_CATEGORIES.items():
        matched = [kw for kw in keywords if kw.lower() in text_lower]
        if matched:
            score_dict[category] = len(matched)
            matched_words_dict[category] = matched
    return score_dict, matched_words_dict


def classify_crm_issue(text: str, negative_clauses=None) -> tuple:
    """
    Identifies the primary issue category mentioned in the customer review.
    When negative_clauses are provided (Mixed Sentiment), prioritizes matching
    on the negative clause so the complaint root cause is tagged accurately.
    Returns: (primary_category, matched_keywords)
    """
    if not isinstance(text, str):
        return "ข้อคิดเห็นทั่วไป (General / Other)", []

    if negative_clauses:
        neg_text = " ".join(str(c) for c in negative_clauses if str(c).strip()).lower()
        if neg_text:
            neg_scores, neg_matched = _match_categories(neg_text)
            if neg_scores:
                best_cat = max(neg_scores, key=neg_scores.get)
                return best_cat, neg_matched[best_cat]

    score_dict, matched_words_dict = _match_categories(text.lower())
    if not score_dict:
        return "ข้อคิดเห็นทั่วไป (General / Other)", []

    best_category = max(score_dict, key=score_dict.get)
    return best_category, matched_words_dict[best_category]


def determine_crm_priority(sentiment: str, issue_category: str) -> dict:
    """
    Assigns an operational priority level for the CRM support team.
    """
    if sentiment == "เชิงลบ":
        if "Product Quality" in issue_category or "Customer Support" in issue_category:
            return {
                "level": "🔴 วิกฤต / ด่วนที่สุด (Critical)",
                "action": "ติดต่อลูกค้าทันทีภายใน 1 ชม. เพื่อตรวจสอบการเคลมหรือขออภัย",
                "color": "#EF4444"
            }
        else:
            return {
                "level": "🟠 เร่งด่วน (High)",
                "action": "ตรวจสอบสถานะการขนส่งหรือการคืนเงินภายใน 4 ชม.",
                "color": "#F97316"
            }
    elif sentiment == "ก่ำกึ่ง (ผสม)":
        return {
            "level": "🟣 ก่ำกึ่ง / มีจุดต้องปรับปรุง (Mixed)",
            "action": f"ลูกค้ามีทั้งคำชมและคำติ — ขอบคุณคำชมและเร่งแก้ไขจุดที่ติ ({issue_category})",
            "color": "#9B87F5"
        }
    elif sentiment == "เชิงกลาง":
        return {
            "level": "🟡 ปกติ (Medium)",
            "action": "จัดเก็บเข้าสู่ระบบติดตามความพึงพอใจทั่วไป",
            "color": "#EAB308"
        }
    else:  # เชิงบวก
        return {
            "level": "🟢 ความพึงพอใจสูง (Low Priority)",
            "action": "ส่งข้อความขอบคุณ หรือแนะนำแคมเปญโปรโมชั่นสำหรับลูกค้าประจำ",
            "color": "#22C55E"
        }


# -*- coding: utf-8 -*-
"""
Builds a standalone, smooth-animated HTML presentation (CS461_Animated_Slides.html)
synchronized 100% with cs461_submission/results/experiment_results.json.
Theme: Warm Cream & Cute Minimalist (#FDF8F1 / #FAF3E8) with soft pastel accents,
hand-crafted animated flat-vector SVG mascots & doodles, smooth transitions,
staggered element animations, chart zoom modal, and bottom Key Takeaway bars.
"""

import os
import json
import base64
import html

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBMISSION_DIR = os.path.join(BASE_DIR, "cs461_submission")
RESULTS_JSON = os.path.join(SUBMISSION_DIR, "results", "experiment_results.json")
FIG_DIR = os.path.join(SUBMISSION_DIR, "figures")
OUT_HTML = os.path.join(BASE_DIR, "CS461_Animated_Slides.html")


def b64_img(filename: str) -> str:
    path = os.path.join(FIG_DIR, filename)
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def esc(text) -> str:
    return html.escape(str(text))


# Cute Flat-Vector Animated SVG Mascots & Thematic Doodles (Warm Pastel Palette)
SVG_COVER_HERO = """
<svg viewBox="0 0 340 270" width="100%" height="100%" aria-label="SentiBot Mascot">
  <defs>
    <radialGradient id="glowWarm" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FFE8C8" stop-opacity="0.95"/>
      <stop offset="100%" stop-color="#FDF8F1" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <circle cx="170" cy="145" r="118" fill="url(#glowWarm)"/>
  <!-- Floating Sentiment Speech Bubbles -->
  <g class="float-slow">
    <rect x="14" y="28" width="108" height="36" rx="16" fill="#EAF6F2" stroke="#9ED3C2" stroke-width="2"/>
    <path d="M40 64 L32 76 L54 64 Z" fill="#EAF6F2" stroke="#9ED3C2" stroke-width="1.5"/>
    <text x="68" y="51" text-anchor="middle" font-size="13" font-weight="700" fill="#206A5D" font-family="Sarabun, sans-serif">ของดีจึ้งมาก!</text>
  </g>
  <g class="float-mid">
    <rect x="218" y="22" width="108" height="36" rx="16" fill="#FFF6E3" stroke="#ECC97A" stroke-width="2"/>
    <path d="M254 58 L244 70 L268 58 Z" fill="#FFF6E3" stroke="#ECC97A" stroke-width="1.5"/>
    <text x="272" y="45" text-anchor="middle" font-size="13" font-weight="700" fill="#8C5E14" font-family="Sarabun, sans-serif">ก่ำกึ่ง (ผสม)</text>
  </g>
  <g class="float-fast">
    <rect x="228" y="182" width="100" height="34" rx="15" fill="#FDF0EA" stroke="#EDAFA0" stroke-width="2"/>
    <text x="278" y="203" text-anchor="middle" font-size="12.5" font-weight="700" fill="#B24A2E" font-family="Sarabun, sans-serif">แพคช้าแต่ดี</text>
  </g>
  <!-- Cute Sparkles -->
  <path class="sparkle" d="M42 152 L46 162 L56 166 L46 170 L42 180 L38 170 L28 166 L38 162 Z" fill="#D49B35"/>
  <circle class="sparkle" cx="305" cy="112" r="5" fill="#D97757"/>
  <circle class="sparkle" cx="62" cy="212" r="4" fill="#2E8B7A"/>
  <!-- Cute AI Robot Buddy (SentiBot) -->
  <g class="bot-bob" transform="translate(88, 68)">
    <!-- Antenna -->
    <line x1="78" y1="22" x2="78" y2="4" stroke="#2C5282" stroke-width="4" stroke-linecap="round"/>
    <circle cx="78" cy="4" r="7" fill="#D97757"/>
    <!-- Left Waving Arm -->
    <g class="wave-arm" style="transform-origin: 24px 104px;">
      <path d="M24 104 C6 92 2 76 10 66" fill="none" stroke="#2C5282" stroke-width="11" stroke-linecap="round"/>
      <circle cx="10" cy="64" r="9" fill="#FFF6E3" stroke="#2C5282" stroke-width="2.5"/>
    </g>
    <!-- Right Arm -->
    <path d="M132 104 C146 112 150 128 140 138" fill="none" stroke="#2C5282" stroke-width="11" stroke-linecap="round"/>
    <circle cx="140" cy="140" r="8" fill="#FFF6E3" stroke="#2C5282" stroke-width="2.5"/>
    <!-- Head -->
    <rect x="26" y="20" width="104" height="70" rx="28" fill="#FFFDF9" stroke="#2C5282" stroke-width="3.5"/>
    <!-- Face Screen -->
    <rect x="38" y="32" width="80" height="44" rx="16" fill="#2C5282"/>
    <!-- Happy Eyes -->
    <path class="blink-eyes" d="M54 51 Q60 43 66 51" fill="none" stroke="#FFE8C8" stroke-width="3.5" stroke-linecap="round"/>
    <path class="blink-eyes" d="M90 51 Q96 43 102 51" fill="none" stroke="#FFE8C8" stroke-width="3.5" stroke-linecap="round"/>
    <!-- Smile & Rosy Cheeks -->
    <path d="M70 60 Q78 67 86 60" fill="none" stroke="#9ED3C2" stroke-width="3" stroke-linecap="round"/>
    <ellipse cx="52" cy="59" rx="5.5" ry="3.2" fill="#F29E85" opacity="0.85"/>
    <ellipse cx="104" cy="59" rx="5.5" ry="3.2" fill="#F29E85" opacity="0.85"/>
    <!-- Ears -->
    <rect x="17" y="44" width="10" height="22" rx="5" fill="#D49B35"/>
    <rect x="129" y="44" width="10" height="22" rx="5" fill="#2E8B7A"/>
    <!-- Body -->
    <rect x="36" y="94" width="84" height="58" rx="22" fill="#FFFDF9" stroke="#2C5282" stroke-width="3.5"/>
    <!-- Heart / Fusion Badge on Chest -->
    <rect x="54" y="106" width="48" height="28" rx="10" fill="#FDF0EA" stroke="#EDAFA0" stroke-width="1.8"/>
    <circle cx="67" cy="120" r="5" fill="#2E8B7A"/>
    <circle cx="89" cy="120" r="5" fill="#D97757"/>
    <path d="M72 120 L84 120" stroke="#2C5282" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Little Feet -->
    <rect x="50" y="152" width="20" height="12" rx="6" fill="#2C5282"/>
    <rect x="86" y="152" width="20" height="12" rx="6" fill="#2C5282"/>
  </g>
</svg>
"""

SVG_MASCOT_BADGES = {
    "intro": """
    <svg viewBox="0 0 88 88" width="70" height="70">
      <circle cx="44" cy="44" r="40" fill="#FFF6E3" stroke="#E8D8C3" stroke-width="2"/>
      <g class="bot-bob">
        <rect x="24" y="25" width="40" height="30" rx="12" fill="#FFFDF9" stroke="#2C5282" stroke-width="2.5"/>
        <rect x="30" y="31" width="28" height="17" rx="7" fill="#2C5282"/>
        <circle cx="38" cy="39" r="2.5" fill="#FFE8C8"/>
        <circle cx="50" cy="39" r="2.5" fill="#FFE8C8"/>
        <line x1="44" y1="25" x2="44" y2="16" stroke="#2C5282" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="44" cy="15" r="3.5" fill="#D97757"/>
        <rect x="31" y="57" width="26" height="15" rx="7" fill="#EAF6F2" stroke="#2E8B7A" stroke-width="2"/>
        <path class="sparkle" d="M68 18 L70 23 L75 25 L70 27 L68 32 L66 27 L61 25 L66 23 Z" fill="#D49B35"/>
      </g>
    </svg>""",
    "eda": """
    <svg viewBox="0 0 88 88" width="66" height="66">
      <circle cx="44" cy="44" r="40" fill="#EAF6F2" stroke="#B5DEC9" stroke-width="2"/>
      <g class="bot-bob">
        <rect x="20" y="52" width="10" height="16" rx="3" fill="#2E8B7A"/>
        <rect x="34" y="38" width="10" height="30" rx="3" fill="#D49B35"/>
        <rect x="48" y="24" width="10" height="44" rx="3" fill="#D97757"/>
        <circle cx="66" cy="28" r="9" fill="#FFFDF9" stroke="#2C5282" stroke-width="2.3"/>
        <circle cx="64" cy="27" r="1.5" fill="#2C5282"/>
        <circle cx="69" cy="27" r="1.5" fill="#2C5282"/>
        <path d="M64 31 Q66.5 33.5 69 31" fill="none" stroke="#D97757" stroke-width="1.6" stroke-linecap="round"/>
      </g>
    </svg>""",
    "pipeline": """
    <svg viewBox="0 0 88 88" width="66" height="66">
      <circle cx="44" cy="44" r="40" fill="#EDF3FA" stroke="#C6D8EC" stroke-width="2"/>
      <g class="bot-bob">
        <!-- Safety Helmet Builder Bot -->
        <path d="M26 36 C26 20 62 20 62 36 Z" fill="#D49B35" stroke="#2C5282" stroke-width="2"/>
        <rect x="22" y="34" width="44" height="5" rx="2.5" fill="#ECC97A" stroke="#2C5282" stroke-width="1.8"/>
        <rect x="28" y="39" width="32" height="22" rx="9" fill="#FFFDF9" stroke="#2C5282" stroke-width="2.4"/>
        <circle cx="38" cy="49" r="2.2" fill="#2C5282"/>
        <circle cx="50" cy="49" r="2.2" fill="#2C5282"/>
        <path d="M40 54 Q44 57 48 54" fill="none" stroke="#D97757" stroke-width="2" stroke-linecap="round"/>
        <!-- Tiny Shield -->
        <path d="M58 52 L70 52 L70 62 C70 67 64 71 64 71 C64 71 58 67 58 62 Z" fill="#2E8B7A" stroke="#FFFDF9" stroke-width="1.5"/>
      </g>
    </svg>""",
    "arch": """
    <svg viewBox="0 0 88 88" width="66" height="66">
      <circle cx="44" cy="44" r="40" fill="#FDF0EA" stroke="#F2C6B6" stroke-width="2"/>
      <g class="bot-bob">
        <!-- Twin Antenna Dual-Branch Bot -->
        <line x1="33" y1="28" x2="26" y2="16" stroke="#2C5282" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="25" cy="15" r="4" fill="#2C5282"/>
        <line x1="55" y1="28" x2="62" y2="16" stroke="#2E8B7A" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="63" cy="15" r="4" fill="#2E8B7A"/>
        <rect x="24" y="27" width="40" height="32" rx="14" fill="#FFFDF9" stroke="#2C5282" stroke-width="2.5"/>
        <rect x="31" y="34" width="26" height="17" rx="7" fill="#2C5282"/>
        <path d="M36 42 Q39 38 42 42" fill="none" stroke="#FFE8C8" stroke-width="2" stroke-linecap="round"/>
        <path d="M46 42 Q49 38 52 42" fill="none" stroke="#FFE8C8" stroke-width="2" stroke-linecap="round"/>
        <circle class="sparkle" cx="44" cy="67" r="7" fill="#D97757"/>
      </g>
    </svg>""",
    "gate": """
    <svg viewBox="0 0 88 88" width="66" height="66">
      <circle cx="44" cy="44" r="40" fill="#FFF6E3" stroke="#F2D89B" stroke-width="2"/>
      <g class="bot-bob">
        <!-- Balance Scale / Gate Bot -->
        <line x1="44" y1="22" x2="44" y2="66" stroke="#2C5282" stroke-width="3.2" stroke-linecap="round"/>
        <line x1="20" y1="34" x2="68" y2="30" stroke="#D97757" stroke-width="3" stroke-linecap="round"/>
        <circle cx="22" cy="46" r="8" fill="#EDF3FA" stroke="#2C5282" stroke-width="2"/>
        <text x="22" y="49" text-anchor="middle" font-size="9" font-weight="700" fill="#2C5282">A</text>
        <circle cx="66" cy="42" r="8" fill="#EAF6F2" stroke="#2E8B7A" stroke-width="2"/>
        <text x="66" y="45" text-anchor="middle" font-size="9" font-weight="700" fill="#2E8B7A">B</text>
        <circle cx="44" cy="22" r="6" fill="#D49B35"/>
      </g>
    </svg>""",
    "curves": """
    <svg viewBox="0 0 88 88" width="66" height="66">
      <circle cx="44" cy="44" r="40" fill="#FFF6E3" stroke="#F2D89B" stroke-width="2"/>
      <g class="bot-bob">
        <!-- Trophy & Star -->
        <path d="M29 26 L59 26 L55 46 C53 53 35 53 33 46 Z" fill="#D49B35" stroke="#2C5282" stroke-width="2.2"/>
        <rect x="40" y="51" width="8" height="11" fill="#2C5282"/>
        <rect x="31" y="61" width="26" height="7" rx="3.5" fill="#2C5282"/>
        <path class="sparkle" d="M44 13 L46.5 19 L53 20 L48 24 L49.5 30 L44 27 L38.5 30 L40 24 L35 20 L41.5 19 Z" fill="#D97757"/>
      </g>
    </svg>""",
    "crm": """
    <svg viewBox="0 0 88 88" width="66" height="66">
      <circle cx="44" cy="44" r="40" fill="#EAF6F2" stroke="#B5DEC9" stroke-width="2"/>
      <g class="bot-bob">
        <!-- Cute Parcel Box & Smiling Shopper Bubble -->
        <rect x="24" y="38" width="38" height="30" rx="6" fill="#ECC97A" stroke="#8C5E14" stroke-width="2.2"/>
        <path d="M24 47 L62 47" stroke="#8C5E14" stroke-width="2"/>
        <rect x="38" y="38" width="10" height="14" fill="#D97757"/>
        <circle cx="58" cy="27" r="11" fill="#FFFDF9" stroke="#2E8B7A" stroke-width="2"/>
        <path d="M53 27 L57 31 L64 23" fill="none" stroke="#2E8B7A" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
    </svg>""",
    "benchmark": """
    <svg viewBox="0 0 88 88" width="66" height="66">
      <circle cx="44" cy="44" r="40" fill="#EDF3FA" stroke="#C6D8EC" stroke-width="2"/>
      <g class="bot-bob">
        <!-- Podium & Gold Medal -->
        <rect x="18" y="48" width="15" height="20" rx="3" fill="#B5DEC9" stroke="#2E8B7A" stroke-width="1.6"/>
        <rect x="36" y="34" width="16" height="34" rx="3" fill="#FFF6E3" stroke="#D49B35" stroke-width="2"/>
        <rect x="55" y="54" width="15" height="14" rx="3" fill="#FDF0EA" stroke="#D97757" stroke-width="1.6"/>
        <circle cx="44" cy="23" r="8" fill="#D49B35" stroke="#2C5282" stroke-width="1.8"/>
        <text x="44" y="26.5" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFDF9">1</text>
      </g>
    </svg>""",
    "detective": """
    <svg viewBox="0 0 88 88" width="66" height="66">
      <circle cx="44" cy="44" r="40" fill="#FDF0EA" stroke="#F2C6B6" stroke-width="2"/>
      <g class="bot-bob">
        <!-- Detective Robot + Magnifying Glass -->
        <rect x="24" y="28" width="32" height="26" rx="10" fill="#FFFDF9" stroke="#2C5282" stroke-width="2.4"/>
        <path d="M22 29 C22 19 58 19 58 29 Z" fill="#7A6A5E" stroke="#3B2F2F" stroke-width="1.8"/>
        <circle cx="35" cy="40" r="2.2" fill="#2C5282"/>
        <circle cx="45" cy="40" r="2.2" fill="#2C5282"/>
        <circle cx="60" cy="54" r="10" fill="#EAF6F2" stroke="#D97757" stroke-width="3"/>
        <line x1="67" y1="61" x2="74" y2="68" stroke="#3B2F2F" stroke-width="4" stroke-linecap="round"/>
      </g>
    </svg>""",
    "bye": """
    <svg viewBox="0 0 88 88" width="72" height="72">
      <circle cx="44" cy="44" r="40" fill="#FFF6E3" stroke="#E8D8C3" stroke-width="2"/>
      <g class="bot-bob">
        <!-- Warm Lightbulb + Cup + Smiling Bot -->
        <circle cx="44" cy="36" r="14" fill="#FFFDF9" stroke="#D49B35" stroke-width="2.5"/>
        <path d="M38 35 Q41 31 44 35" fill="none" stroke="#2C5282" stroke-width="2" stroke-linecap="round"/>
        <path d="M44 35 Q47 31 50 35" fill="none" stroke="#2C5282" stroke-width="2" stroke-linecap="round"/>
        <path d="M40 41 Q44 45 48 41" fill="none" stroke="#D97757" stroke-width="2" stroke-linecap="round"/>
        <rect x="38" y="50" width="12" height="7" rx="3" fill="#2C5282"/>
        <!-- Glowing rays -->
        <path class="sparkle" d="M20 26 L26 30 M68 26 L62 30 M44 14 L44 19" stroke="#D97757" stroke-width="2.5" stroke-linecap="round"/>
        <path d="M30 62 C36 58 52 58 58 62 L55 71 L33 71 Z" fill="#2E8B7A"/>
      </g>
    </svg>"""
}

SVG_PROBLEM_HERO = """
<svg viewBox="0 0 280 240" width="100%" height="100%" aria-label="Thai NLP Challenge">
  <g class="float-slow">
    <ellipse cx="92" cy="48" rx="34" ry="26" fill="#9ED3C2" opacity="0.85"/>
    <text x="92" y="57" text-anchor="middle" font-size="28" font-weight="700" fill="#FFFDF9">?</text>
  </g>
  <g class="float-mid">
    <ellipse cx="192" cy="64" rx="42" ry="32" fill="#E88B72" opacity="0.9"/>
    <text x="192" y="75" text-anchor="middle" font-size="34" font-weight="700" fill="#FFFDF9">?</text>
  </g>
  <g class="float-fast">
    <ellipse cx="222" cy="134" rx="28" ry="22" fill="#ECC97A" opacity="0.95"/>
    <text x="222" y="142" text-anchor="middle" font-size="24" font-weight="700" fill="#3B2F2F">?</text>
  </g>
  <path class="sparkle" d="M52 84 L55 92 L63 95 L55 98 L52 106 L49 98 L41 95 L49 92 Z" fill="#D49B35"/>
  <path class="sparkle" d="M236 32 L239 39 L246 42 L239 45 L236 52 L233 45 L226 42 L233 39 Z" fill="#D49B35"/>
  <g class="bot-bob" transform="translate(56, 86)">
    <line x1="52" y1="18" x2="42" y2="2" stroke="#2C5282" stroke-width="3.5" stroke-linecap="round"/>
    <circle cx="40" cy="2" r="6" fill="#D49B35"/>
    <rect x="18" y="18" width="76" height="56" rx="22" fill="#FFFDF9" stroke="#2C5282" stroke-width="3.2"/>
    <rect x="28" y="28" width="56" height="36" rx="14" fill="#2C5282"/>
    <circle cx="46" cy="45" r="6" fill="#FFFDF9"/>
    <circle cx="47" cy="45" r="2.8" fill="#2C5282"/>
    <circle cx="66" cy="45" r="6" fill="#FFFDF9"/>
    <circle cx="67" cy="45" r="2.8" fill="#2C5282"/>
    <path d="M53 55 Q56 52 59 55" fill="none" stroke="#FFE8C8" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="28" y="76" width="54" height="44" rx="18" fill="#FFFDF9" stroke="#2C5282" stroke-width="3.2"/>
    <circle cx="55" cy="98" r="10" fill="#9ED3C2"/>
    <rect x="34" y="120" width="16" height="10" rx="5" fill="#2C5282"/>
    <rect x="60" y="120" width="16" height="10" rx="5" fill="#2C5282"/>
    <!-- Magnifying Glass -->
    <circle cx="108" cy="52" r="18" fill="#EDF3FA" stroke="#2C5282" stroke-width="4.5"/>
    <line x1="98" y1="67" x2="88" y2="86" stroke="#2C5282" stroke-width="6" stroke-linecap="round"/>
  </g>
</svg>
"""

SVG_SCALE_8MODELS = """
<svg viewBox="0 0 360 230" width="100%" height="100%" aria-label="8 Models Fair Comparison">
  <!-- Base & Pillar -->
  <rect x="118" y="196" width="124" height="14" rx="7" fill="#2C5282"/>
  <path d="M134 196 C140 176 220 176 226 196 Z" fill="#3B6998"/>
  <rect x="172" y="96" width="16" height="86" rx="6" fill="#2C5282"/>
  <!-- Balanced Beam -->
  <line x1="68" y1="144" x2="292" y2="144" stroke="#2C5282" stroke-width="7" stroke-linecap="round"/>
  <circle cx="180" cy="144" r="14" fill="#D49B35" stroke="#2C5282" stroke-width="3.5"/>
  <!-- Referee Bot in Center -->
  <g class="bot-bob" transform="translate(150, 56)">
    <line x1="30" y1="14" x2="30" y2="3" stroke="#2C5282" stroke-width="3" stroke-linecap="round"/>
    <circle cx="30" cy="3" r="4.5" fill="#D49B35"/>
    <rect x="10" y="14" width="40" height="30" rx="12" fill="#FFFDF9" stroke="#2C5282" stroke-width="2.8"/>
    <rect x="16" y="20" width="28" height="18" rx="7" fill="#2C5282"/>
    <path d="M21 29 Q24 25 27 29" fill="none" stroke="#FFE8C8" stroke-width="2.2" stroke-linecap="round"/>
    <path d="M33 29 Q36 25 39 29" fill="none" stroke="#FFE8C8" stroke-width="2.2" stroke-linecap="round"/>
    <rect x="16" y="45" width="28" height="26" rx="9" fill="#EDF3FA" stroke="#2C5282" stroke-width="2.6"/>
    <!-- Flag -->
    <line x1="50" y1="52" x2="50" y2="20" stroke="#3B2F2F" stroke-width="2.5"/>
    <path d="M50 20 L68 27 L50 34 Z" fill="#D97757"/>
  </g>
  <!-- Left Pan: 4 DL Models -->
  <g class="float-slow">
    <path d="M32 132 L124 132 C118 148 38 148 32 132 Z" fill="#ECC97A" stroke="#8C5E14" stroke-width="2"/>
    <rect x="40" y="94" width="36" height="36" rx="9" fill="#E88B72" stroke="#FFFDF9" stroke-width="2"/>
    <text x="58" y="116" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFDF9">Fusion</text>
    <rect x="78" y="94" width="36" height="36" rx="9" fill="#ECC97A" stroke="#FFFDF9" stroke-width="2"/>
    <text x="96" y="116" text-anchor="middle" font-size="10.5" font-weight="700" fill="#3B2F2F">CNN</text>
    <rect x="40" y="56" width="36" height="36" rx="9" fill="#9ED3C2" stroke="#FFFDF9" stroke-width="2"/>
    <text x="58" y="78" text-anchor="middle" font-size="10" font-weight="700" fill="#1E6B5D">BiLSTM</text>
    <rect x="78" y="56" width="36" height="36" rx="9" fill="#EDF3FA" stroke="#2C5282" stroke-width="1.8"/>
    <text x="96" y="78" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2C5282">ResMLP</text>
  </g>
  <!-- Right Pan: 4 ML Models -->
  <g class="float-mid">
    <path d="M236 132 L328 132 C322 148 242 148 236 132 Z" fill="#ECC97A" stroke="#8C5E14" stroke-width="2"/>
    <rect x="244" y="94" width="36" height="36" rx="9" fill="#ECC97A" stroke="#FFFDF9" stroke-width="2"/>
    <text x="262" y="116" text-anchor="middle" font-size="10.5" font-weight="700" fill="#3B2F2F">LogReg</text>
    <rect x="282" y="94" width="36" height="36" rx="9" fill="#2C5282" stroke="#FFFDF9" stroke-width="2"/>
    <text x="300" y="116" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFDF9">SVM</text>
    <rect x="244" y="56" width="36" height="36" rx="9" fill="#E88B72" stroke="#FFFDF9" stroke-width="2"/>
    <text x="262" y="78" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFDF9">NB</text>
    <rect x="282" y="56" width="36" height="36" rx="9" fill="#77B5A6" stroke="#FFFDF9" stroke-width="2"/>
    <text x="300" y="78" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFDF9">RF</text>
  </g>
</svg>
"""

SVG_STORE_CRM = """
<svg viewBox="0 0 340 185" width="100%" height="100%" aria-label="E-Commerce Store CRM">
  <!-- Storefront Window -->
  <rect x="128" y="34" width="122" height="126" rx="12" fill="#EDF3FA" stroke="#2C5282" stroke-width="3"/>
  <rect x="128" y="34" width="122" height="22" rx="10" fill="#2C5282"/>
  <circle cx="142" cy="45" r="3.5" fill="#E88B72"/>
  <circle cx="153" cy="45" r="3.5" fill="#ECC97A"/>
  <circle cx="164" cy="45" r="3.5" fill="#9ED3C2"/>
  <!-- Striped Awning -->
  <path d="M122 54 L256 54 L248 78 L130 78 Z" fill="#E88B72" stroke="#2C5282" stroke-width="2"/>
  <rect x="148" y="54" width="18" height="24" fill="#FFFDF9"/>
  <rect x="184" y="54" width="18" height="24" fill="#FFFDF9"/>
  <rect x="220" y="54" width="18" height="24" fill="#FFFDF9"/>
  <!-- Shopping Bag Inside -->
  <rect x="150" y="96" width="40" height="44" rx="6" fill="#ECC97A" stroke="#8C5E14" stroke-width="2"/>
  <path d="M161 96 C161 84 179 84 179 96" fill="none" stroke="#2C5282" stroke-width="2.5"/>
  <rect x="200" y="96" width="34" height="7" rx="3.5" fill="#9ED3C2"/>
  <rect x="200" y="110" width="28" height="7" rx="3.5" fill="#C6D8EC"/>
  <rect x="200" y="124" width="32" height="7" rx="3.5" fill="#F2C6B6"/>
  <!-- Floating Star Bubbles -->
  <g class="float-slow">
    <rect x="224" y="14" width="92" height="28" rx="12" fill="#FFF6E3" stroke="#ECC97A" stroke-width="2"/>
    <text x="270" y="32" text-anchor="middle" font-size="13" font-weight="700" fill="#D49B35">★★★★★</text>
  </g>
  <g class="float-mid">
    <rect x="242" y="58" width="84" height="26" rx="12" fill="#EAF6F2" stroke="#9ED3C2" stroke-width="2"/>
    <text x="284" y="75" text-anchor="middle" font-size="12" font-weight="700" fill="#2E8B7A">★★★★☆</text>
  </g>
  <g class="float-fast">
    <rect x="234" y="102" width="84" height="26" rx="12" fill="#FDF0EA" stroke="#EDAFA0" stroke-width="2"/>
    <text x="276" y="119" text-anchor="middle" font-size="12" font-weight="700" fill="#D97757">★★★☆☆</text>
  </g>
  <!-- Cute Robot Inspector -->
  <g class="bot-bob" transform="translate(46, 54)">
    <line x1="40" y1="14" x2="36" y2="2" stroke="#2C5282" stroke-width="3" stroke-linecap="round"/>
    <circle cx="35" cy="2" r="5" fill="#D49B35"/>
    <rect x="12" y="14" width="56" height="42" rx="16" fill="#FFFDF9" stroke="#2C5282" stroke-width="2.8"/>
    <rect x="20" y="22" width="40" height="26" rx="10" fill="#2C5282"/>
    <path d="M27 35 Q31 30 35 35" fill="none" stroke="#FFE8C8" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M45 35 Q49 30 53 35" fill="none" stroke="#FFE8C8" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="20" y="58" width="40" height="34" rx="12" fill="#FFFDF9" stroke="#2C5282" stroke-width="2.8"/>
    <circle cx="40" cy="75" r="7" fill="#9ED3C2"/>
    <rect x="23" y="93" width="13" height="9" rx="4.5" fill="#2C5282"/>
    <rect x="44" y="93" width="13" height="9" rx="4.5" fill="#2C5282"/>
    <circle cx="78" cy="52" r="14" fill="#EDF3FA" stroke="#2C5282" stroke-width="3.8"/>
    <line x1="69" y1="62" x2="60" y2="75" stroke="#2C5282" stroke-width="5" stroke-linecap="round"/>
  </g>
</svg>
"""


def main():
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    ds = data["dataset"]
    classical = {m["model_name"]: m for m in data["classical_baselines"]}
    dl = {m["model_name"]: m for m in data["deep_learning_models"]}

    lr_base = classical["TF-IDF + Logistic Regression (Balanced)"]
    svc_base = classical["TF-IDF + LinearSVC (Calibrated)"]
    cnn = dl["TextCNN (k=2,3,4)"]
    lstm = dl["BiLSTM + Additive Attention"]
    lex_mlp = dl["Subword-Lexical Residual MLP (Ablation)"]
    fusion = dl["ThaiSentiFusionNet (Proposed)"]
    gate = fusion["gate_analysis"]

    img_eda = b64_img("fig1_dataset_eda.png")
    img_pipe = b64_img("fig_pipeline.png")
    img_arch = b64_img("fig_architecture.png")
    img_curves = b64_img("fig2_training_curves.png")
    img_attn = b64_img("fig5_per_class_and_attention.png")
    img_cmp = b64_img("fig3_model_comparison.png")
    img_cm = b64_img("fig4_confusion_matrices.png")

    html_content = f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>CS461 Presentation · ThaiSentiFusionNet (Warm Cream &amp; Cute Minimal)</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=Sarabun:wght@400;500;600;700&display=swap" rel="stylesheet"/>
<style>
  :root {{
    --bg: #FDF8F1;
    --bg-soft: #FAF3E8;
    --surface: #FFFDF9;
    --navy: #2C5282;
    --navy-light: #EDF3FA;
    --navy-border: #C6D8EC;
    --teal: #2E8B7A;
    --teal-light: #EAF6F2;
    --teal-border: #B5DEC9;
    --amber: #D49B35;
    --amber-light: #FFF6E3;
    --amber-border: #F2D89B;
    --coral: #D97757;
    --coral-light: #FDF0EA;
    --coral-border: #F2C6B6;
    --text: #3B2F2F;
    --muted: #7A6A5E;
    --border: #E8D8C3;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: 100%;
    background: #2B211B;
    font-family: 'Sarabun', 'Thonburi', 'Tahoma', sans-serif;
    color: var(--text);
    overflow: hidden;
    user-select: none;
  }}

  /* Cozy Warm Latte Ambient Viewport */
  .viewport {{
    width: 100vw;
    height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 12px 16px 56px 16px;
    background: radial-gradient(circle at top right, #4A3B32 0%, #2B211B 100%);
  }}
  .deck {{
    position: relative;
    width: min(100%, calc((100vh - 72px) * 16 / 9));
    aspect-ratio: 16 / 9;
    background: var(--bg);
    border-radius: 20px;
    border: 2px solid #EBDCCB;
    box-shadow: 0 24px 60px rgba(24, 15, 10, 0.45);
    overflow: hidden;
  }}

  /* Gentle Warm Ambient Pastel Blobs behind Slides */
  .deck::before, .deck::after {{
    content: "";
    position: absolute;
    border-radius: 50%;
    pointer-events: none;
    z-index: 0;
  }}
  .deck::before {{
    width: 340px; height: 340px;
    top: -120px; right: -90px;
    background: radial-gradient(circle, rgba(255, 224, 182, 0.48) 0%, rgba(253, 248, 241, 0) 72%);
  }}
  .deck::after {{
    width: 300px; height: 300px;
    bottom: -110px; left: -80px;
    background: radial-gradient(circle, rgba(181, 222, 201, 0.36) 0%, rgba(253, 248, 241, 0) 72%);
  }}

  /* Cute SVG Micro Animations */
  @keyframes botBob {{
    0%, 100% {{ transform: translateY(0px); }}
    50% {{ transform: translateY(-5px); }}
  }}
  @keyframes floatBubble {{
    0%, 100% {{ transform: translateY(0px) rotate(0deg); }}
    50% {{ transform: translateY(-6px) rotate(1.2deg); }}
  }}
  @keyframes waveArm {{
    0%, 100% {{ transform: rotate(0deg); }}
    50% {{ transform: rotate(-16deg); }}
  }}
  @keyframes sparklePulse {{
    0%, 100% {{ opacity: 0.72; transform: scale(0.95); }}
    50% {{ opacity: 1; transform: scale(1.1); }}
  }}
  .bot-bob {{ animation: botBob 3.4s ease-in-out infinite; }}
  .float-slow {{ animation: floatBubble 4.2s ease-in-out infinite; }}
  .float-mid {{ animation: floatBubble 3.6s ease-in-out infinite 0.5s; }}
  .float-fast {{ animation: floatBubble 3.1s ease-in-out infinite 0.9s; }}
  .wave-arm {{ animation: waveArm 1.8s ease-in-out infinite; }}
  .sparkle {{ animation: sparklePulse 2.4s ease-in-out infinite; transform-box: fill-box; transform-origin: center; }}

  /* Top Progress Bar */
  .progress-track {{
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 5px;
    background: #EFE3D3;
    z-index: 30;
  }}
  .progress-fill {{
    height: 100%;
    background: linear-gradient(90deg, var(--coral) 0%, var(--amber) 50%, var(--teal) 100%);
    transition: width 0.55s var(--ease);
    width: 9%;
  }}

  /* Slides & Smooth Transitions */
  .slide {{
    position: absolute;
    inset: 0;
    z-index: 2;
    padding: 2.4% 3.3% 2.0% 3.3%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: transparent;
    opacity: 0;
    pointer-events: none;
    transform: translateX(36px) scale(0.985);
    transition: opacity 0.52s var(--ease), transform 0.58s var(--ease);
  }}
  .slide.prev-slide {{
    transform: translateX(-36px) scale(0.985);
  }}
  .deck[data-transition="dissolve"] .slide {{
    transform: scale(1.0);
  }}
  .deck[data-transition="zoom"] .slide {{
    transform: scale(0.94);
  }}
  .slide.active {{
    opacity: 1;
    pointer-events: auto;
    transform: translateX(0) scale(1);
    z-index: 10;
  }}

  /* Staggered Entrance Animations */
  .anim {{
    opacity: 0;
    transform: translateY(14px);
    transition: opacity 0.52s var(--ease), transform 0.56s var(--ease);
    transition-delay: calc(var(--d, 0) * 90ms);
  }}
  .slide.active .anim {{
    opacity: 1;
    transform: translateY(0);
  }}

  /* Header Bar with Cute Mascot Slot */
  .slide-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    border-bottom: 1.8px dashed var(--border);
    padding-bottom: 8px;
    flex-shrink: 0;
  }}
  .head-left {{
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
  }}
  .mascot-mini {{
    flex-shrink: 0;
    width: clamp(46px, 4.5vw, 62px);
    height: clamp(46px, 4.5vw, 62px);
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .mascot-mini svg {{ width: 100%; height: 100%; }}
  .title-stack {{
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}
  .eyebrow {{
    font-size: clamp(10px, 1.02vw, 12.5px);
    font-weight: 700;
    color: var(--coral);
    letter-spacing: 0.4px;
    text-transform: uppercase;
  }}
  .slide-title {{
    font-size: clamp(17.5px, 1.95vw, 26.5px);
    font-weight: 700;
    color: var(--navy);
    line-height: 1.22;
  }}
  .badges {{
    display: flex;
    gap: 6px;
    align-items: center;
    flex-shrink: 0;
  }}
  .pill {{
    font-size: clamp(10px, 0.92vw, 12px);
    font-weight: 700;
    padding: 4px 11px;
    border-radius: 999px;
    background: var(--navy-light);
    color: var(--navy);
    border: 1.5px solid var(--navy-border);
  }}
  .pill.focus {{
    background: var(--amber-light);
    color: #8C5E14;
    border-color: var(--amber-border);
  }}
  .pill.anim-hint {{
    background: var(--coral-light);
    color: #9C4227;
    border-color: var(--coral-border);
    font-size: clamp(9.5px, 0.84vw, 11px);
  }}

  /* Main Body Layouts */
  .slide-body {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: center;
    min-height: 0;
    padding: 9px 0;
  }}
  .split {{
    display: grid;
    grid-template-columns: 1.12fr 0.96fr;
    gap: 16px;
    align-items: stretch;
    height: 100%;
    min-height: 0;
  }}
  .split.wide-right {{
    grid-template-columns: 1.02fr 1.05fr;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    align-items: stretch;
  }}
  .grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    align-items: stretch;
  }}
  .grid-4 {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    align-items: stretch;
  }}

  /* Visual Card & Warm Explain Card */
  .fig-card {{
    background: var(--surface);
    border: 1.5px solid var(--border);
    border-radius: 16px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    min-height: 0;
    cursor: zoom-in;
    box-shadow: 0 4px 14px rgba(105, 78, 52, 0.06);
    transition: box-shadow 0.25s ease, transform 0.25s ease;
  }}
  .fig-card:hover {{
    box-shadow: 0 10px 26px rgba(105, 78, 52, 0.14);
    transform: translateY(-2px);
  }}
  .fig-card img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    border-radius: 10px;
  }}
  .fig-hint {{
    margin-top: 5px;
    font-size: clamp(9px, 0.85vw, 11px);
    color: var(--muted);
    font-weight: 600;
  }}

  .card {{
    background: var(--surface);
    border: 1.5px solid var(--border);
    border-radius: 16px;
    padding: 12px 15px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 7px;
    box-shadow: 0 4px 14px rgba(105, 78, 52, 0.05);
  }}
  .card.navy-tint {{ background: var(--navy-light); border-color: var(--navy-border); }}
  .card.teal-tint {{ background: var(--teal-light); border-color: var(--teal-border); }}
  .card.amber-tint {{ background: var(--amber-light); border-color: var(--amber-border); }}
  .card.coral-tint {{ background: var(--coral-light); border-color: var(--coral-border); }}

  .card h3 {{
    font-size: clamp(13px, 1.25vw, 16px);
    font-weight: 700;
    color: var(--navy);
    margin-bottom: 2px;
  }}
  .card.teal-tint h3 {{ color: #1E6B5D; }}
  .card.amber-tint h3 {{ color: #8C5E14; }}
  .card.coral-tint h3 {{ color: #A64428; }}

  .explain-list {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .explain-list li {{
    font-size: clamp(11.5px, 1.1vw, 14.3px);
    line-height: 1.46;
    color: var(--text);
    padding-left: 15px;
    position: relative;
  }}
  .explain-list li::before {{
    content: "";
    position: absolute;
    left: 0;
    top: 7px;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--coral);
  }}
  .explain-list li code {{
    background: var(--bg-soft);
    color: var(--navy);
    padding: 1px 5px;
    border-radius: 5px;
    font-size: 0.92em;
    border: 1px solid var(--border);
  }}
  .kpi-num {{
    font-size: clamp(22px, 2.5vw, 32px);
    font-weight: 700;
    color: var(--coral);
    line-height: 1.1;
  }}
  .kpi-lbl {{
    font-size: clamp(11px, 0.98vw, 13px);
    color: var(--muted);
    font-weight: 600;
  }}

  /* Cute Doodle Chips inside Intro/Cover */
  .slang-chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 2px;
  }}
  .chip {{
    font-size: clamp(10.5px, 0.95vw, 12px);
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--bg-soft);
    border: 1.2px solid var(--border);
    color: var(--text);
  }}

  /* Cozy Bottom Key Takeaway Bar */
  .takeaway {{
    flex-shrink: 0;
    background: linear-gradient(90deg, #FFF5E4 0%, #EAF6F2 100%);
    border: 1.5px solid var(--border);
    border-left: 6px solid var(--coral);
    border-radius: 12px;
    padding: 8px 14px;
    font-size: clamp(11.5px, 1.08vw, 13.8px);
    line-height: 1.4;
    color: var(--text);
  }}
  .takeaway b {{
    color: var(--navy);
  }}

  /* Cover Slide Specific */
  .cover-wrap {{
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 1.6% 1.4%;
  }}
  .cover-hero {{
    display: grid;
    grid-template-columns: 1.32fr 0.85fr;
    gap: 14px;
    align-items: center;
  }}
  .cover-tag {{
    display: inline-block;
    width: fit-content;
    background: var(--coral);
    color: #FFFDF9;
    font-size: clamp(11px, 1.02vw, 13px);
    font-weight: 700;
    padding: 6px 16px;
    border-radius: 999px;
    box-shadow: 0 4px 10px rgba(217, 119, 87, 0.25);
  }}
  .cover-title {{
    font-size: clamp(24px, 3.0vw, 42px);
    font-weight: 700;
    color: var(--navy);
    line-height: 1.18;
    margin: 12px 0 8px 0;
  }}
  .cover-sub {{
    font-size: clamp(14px, 1.48vw, 20px);
    font-weight: 600;
    color: var(--teal);
    line-height: 1.42;
  }}
  .cover-mascot {{
    height: clamp(170px, 23vw, 270px);
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .member-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-top: 6px;
  }}
  .member-card {{
    background: var(--surface);
    border: 1.5px solid var(--border);
    border-top: 5px solid var(--navy);
    border-radius: 14px;
    padding: 10px 12px;
    box-shadow: 0 3px 10px rgba(105, 78, 52, 0.05);
  }}
  .member-card .m-name {{ font-size: clamp(12px, 1.12vw, 14.5px); font-weight: 700; color: var(--text); }}
  .member-card .m-id {{ font-size: clamp(11px, 0.95vw, 12.5px); color: var(--muted); margin-top: 2px; }}
  .member-card .m-role {{ font-size: clamp(10px, 0.9vw, 11.8px); color: var(--teal); font-weight: 700; margin-top: 5px; }}

  /* Warm Espresso Controls Bar */
  .controls {{
    position: fixed;
    bottom: 10px;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: 10px;
    background: rgba(59, 47, 47, 0.92);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 245, 228, 0.22);
    border-radius: 999px;
    padding: 6px 14px;
    color: #FDF8F1;
    font-size: 13px;
    z-index: 40;
  }}
  .controls button, .controls select {{
    background: rgba(255, 248, 238, 0.14);
    color: #FDF8F1;
    border: 1px solid rgba(255, 245, 228, 0.22);
    border-radius: 999px;
    padding: 4px 12px;
    font-family: inherit;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.2s;
  }}
  .controls button:hover, .controls select:hover {{
    background: rgba(217, 119, 87, 0.45);
  }}
  .controls select option {{
    background: #3B2F2F;
    color: #FDF8F1;
  }}
  .counter {{
    font-weight: 700;
    min-width: 54px;
    text-align: center;
    font-variant-numeric: tabular-nums;
  }}

  /* Zoom Modal & Notes Drawer */
  .modal {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(43, 33, 27, 0.9);
    z-index: 60;
    align-items: center;
    justify-content: center;
    padding: 28px;
    cursor: zoom-out;
  }}
  .modal.open {{ display: flex; }}
  .modal img {{
    max-width: 96vw;
    max-height: 92vh;
    background: #FFFDF9;
    border-radius: 14px;
    padding: 10px;
    border: 3px solid #E8D8C3;
  }}
</style>
</head>
<body>

<div class="viewport">
  <div class="deck" id="deck" data-transition="slide">
    <div class="progress-track"><div class="progress-fill" id="progress"></div></div>

    <!-- SLIDE 1: COVER -->
    <section class="slide active">
      <div class="cover-wrap">
        <div class="cover-hero" style="flex:1;">
          <div>
            <div class="cover-tag anim" style="--d:0">CS461 Neural Networks and Deep Learning</div>
            <h1 class="cover-title anim" style="--d:1">CS461 Deep Learning<br/>Final Project</h1>
            <p class="cover-sub anim" style="--d:2">Thai Customer Review Sentiment<br/>&amp; Multi-Aspect Analysis</p>
            <div class="anim" style="--d:2; margin-top:16px; font-size:clamp(13px, 1.2vw, 16px); color:var(--text); line-height:1.5;">
              <span style="color:var(--muted); font-weight:600;">เสนอ</span><br/>
              <b style="color:var(--navy);">อ.นริชา ชัยวงค์</b>
            </div>
          </div>
          <div class="cover-mascot anim" style="--d:2">
            {SVG_COVER_HERO}
          </div>
        </div>
        <div class="anim" style="--d:3">
          <div style="font-size: 13px; font-weight: 700; color: var(--muted); margin-bottom: 6px;">สมาชิก</div>
          <div class="member-grid">
            <div class="member-card">
              <div class="m-name">นราทร ศุภสุวรณพงษ์</div>
              <div class="m-id">1660704568</div>
            </div>
            <div class="member-card" style="border-top-color: var(--teal);">
              <div class="m-name">วิษณุ เดวี</div>
              <div class="m-id">1660704048</div>
            </div>
            <div class="member-card" style="border-top-color: var(--amber);">
              <div class="m-name">ณัฏฐกิตติ์ สุทธิเกษมคุณ</div>
              <div class="m-id">1660702562</div>
            </div>
            <div class="member-card" style="border-top-color: var(--coral);">
              <div class="m-name">นฤเบศ จีนล้ำเลิศ</div>
              <div class="m-id">1660703750</div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- SLIDE 2: WHY THAI SENTIMENT -->
    <section class="slide">
      <div class="slide-head anim" style="--d:0">
        <div class="head-left">
          <div class="mascot-mini">{SVG_MASCOT_BADGES["intro"]}</div>
          <div class="title-stack">
            <span class="eyebrow">โจทย์ท้าทาย 2 ชั้น — ทั้งภาษาและข้อมูล</span>
            <h2 class="slide-title">ทำไมต้องวิเคราะห์รีวิวภาษาไทย</h2>
          </div>
        </div>
      </div>
      <div class="slide-body">
        <div style="display:grid; grid-template-columns: 1fr 1fr 0.85fr; gap:16px; align-items:stretch; height:88%;" class="anim" style="--d:1">
          <div class="card" style="justify-content:flex-start; padding:22px 20px;">
            <div class="kpi-num" style="font-size:clamp(28px, 3vw, 40px); color:var(--coral);">01</div>
            <h3 style="font-size:clamp(16px, 1.55vw, 21px); margin-top:6px;">ภาษาไทยไม่เว้นวรรค</h3>
            <p style="font-size:clamp(13px, 1.2vw, 16px); line-height:1.6; color:var(--text); margin-top:6px;">
              มีสแลงและความหมายก่ำกึ่ง<br/>เช่น <b>5555</b> &bull; <b>จึ้ง</b> &bull; <b>ก่ำกึ่ง</b>
            </p>
            <div class="slang-chips" style="margin-top:auto;">
              <span class="chip">5555</span>
              <span class="chip">จึ้ง</span>
              <span class="chip">ก่ำกึ่ง</span>
              <span class="chip">ตรงปกไม่จกตา</span>
            </div>
          </div>
          <div class="card" style="background:var(--bg-soft); justify-content:flex-start; padding:22px 20px;">
            <div class="kpi-num" style="font-size:clamp(28px, 3vw, 40px); color:var(--teal);">02</div>
            <h3 style="font-size:clamp(16px, 1.55vw, 21px); margin-top:6px;">ข้อมูลไม่สมดุล</h3>
            <p style="font-size:clamp(13px, 1.2vw, 16px); line-height:1.6; color:var(--text); margin-top:6px;">
              Wisesight <b>26,737 รีวิว</b><br/>
              กลาง <b>55.7%</b> &bull; ลบ <b>26.1%</b><br/>
              บวก <b>18.3%</b>
            </p>
            <div class="slang-chips" style="margin-top:auto;">
              <span class="chip">กลาง 55.7%</span>
              <span class="chip">ลบ 26.1%</span>
              <span class="chip">บวก 18.3%</span>
            </div>
          </div>
          <div style="display:flex; align-items:center; justify-content:center;">
            {SVG_PROBLEM_HERO}
          </div>
        </div>
      </div>
      <div class="takeaway anim" style="--d:2">
        <b>สรุป:</b> เราแก้โจทย์ภาษาไทยจริงที่ไม่สมดุล
      </div>
    </section>

    <!-- SLIDE 3: DATASET & EDA -->
    <section class="slide">
      <div class="slide-head anim" style="--d:0">
        <div class="head-left">
          <div class="mascot-mini">{SVG_MASCOT_BADGES["eda"]}</div>
          <div class="title-stack">
            <span class="eyebrow">Dataset &amp; Exploratory Data Analysis</span>
            <h2 class="slide-title">เจาะลึก Dataset &amp; EDA</h2>
          </div>
        </div>
      </div>
      <div class="slide-body">
        <div class="split">
          <div class="fig-card anim" style="--d:1" onclick="zoomImg(this)">
            <img src="{img_eda}" alt="Dataset EDA"/>
            <div class="fig-hint">คลิกที่ภาพเพื่อขยาย · ข้อมูลจริงจาก Wisesight Sentiment Corpus</div>
          </div>
          <div class="card anim" style="--d:2">
            <ul class="explain-list" style="gap:14px;">
              <li><b>คัด 26,162 ตัวอย่าง</b><br/>Train <b>20,013</b> &bull; Val <b>3,532</b> &bull; Test <b>2,617</b></li>
              <li><b>PyThaiNLP newmm: Median 10 คำ, P95 71 คำ</b><br/>จึงตั้ง <code>MAX_LEN = 80</code></li>
              <li><b>รีวิวร้านค้า 240 รายการ</b><br/>สำหรับทดสอบภาษาสแลงและระบบคัดกรองประเด็นปัญหา CRM</li>
            </ul>
          </div>
        </div>
      </div>
      <div class="takeaway anim" style="--d:3">
        <b>สรุป:</b> ค่า 80 คำและถ่วงน้ำหนักมาจากสถิติจริง
      </div>
    </section>

    <!-- SLIDE 4: ZERO-LEAKAGE PIPELINE -->
    <section class="slide">
      <div class="slide-head anim" style="--d:0">
        <div class="head-left">
          <div class="mascot-mini">{SVG_MASCOT_BADGES["pipeline"]}</div>
          <div class="title-stack">
            <span class="eyebrow">End-to-End Thai Sentiment &amp; CRM Pipeline</span>
            <h2 class="slide-title">ไปป์ไลน์ป้องกัน Data Leakage</h2>
          </div>
        </div>
      </div>
      <div class="slide-body">
        <div class="split wide-right">
          <div class="fig-card anim" style="--d:1" onclick="zoomImg(this)">
            <img src="{img_pipe}" alt="Pipeline"/>
            <div class="fig-hint">คลิกที่ภาพเพื่อขยาย · End-to-End Thai Sentiment &amp; CRM Pipeline</div>
          </div>
          <div class="card anim" style="--d:2">
            <ul class="explain-list" style="gap:14px;">
              <li><b>Fit Vocab 13,041 จาก Train เท่านั้น</b><br/>ร่วมกับ <code>clean_text</code> + <code>PyThaiNLP newmm</code> + <code>CUSTOM_DICT</code> (คงคำปฏิเสธ)</li>
              <li><b>Dual TF-IDF 20,000 มิติ จาก Train เท่านั้น</b><br/>Word 1–2g (8,000) + Char_wb 3–5g (12,000) ป้องกันข้อมูลรั่วไหล</li>
              <li><b>Soft Weight w<sup>0.5</sup> + Label Smoothing 0.05</b><br/>ลดปัญหาคลาสไม่สมดุลและป้องกัน Overfitting</li>
            </ul>
          </div>
        </div>
      </div>
      <div class="takeaway anim" style="--d:3">
        <b>สรุป:</b> วัดผลยุติธรรม 100% ตั้งแต่ต้นน้ำ
      </div>
    </section>

    <!-- SLIDE 5: MODEL ARCHITECTURE -->
    <section class="slide">
      <div class="slide-head anim" style="--d:0">
        <div class="head-left">
          <div class="mascot-mini">{SVG_MASCOT_BADGES["arch"]}</div>
          <div class="title-stack">
            <span class="eyebrow">Dual-Branch ที่มองทั้งลำดับคำและรูปแบบสแลง</span>
            <h2 class="slide-title">สถาปัตยกรรม ThaiSentiFusionNet</h2>
          </div>
        </div>
      </div>
      <div class="slide-body">
        <div class="split">
          <div class="fig-card anim" style="--d:1" onclick="zoomImg(this)">
            <img src="{img_arch}" alt="Architecture"/>
            <div class="fig-hint">คลิกที่ภาพเพื่อขยาย · โครงสร้าง Tensor และพารามิเตอร์รวม 4,478,403 ค่า</div>
          </div>
          <div class="card anim" style="--d:2">
            <ul class="explain-list" style="gap:13px;">
              <li><b>4,478,403 พารามิเตอร์</b></li>
              <li><b>สาย A: BiGRU + Attention</b><br/>จับลำดับคำและคำขัดแย้ง (<code>Embedding 128</code> &rarr; <code>BiGRU 96×2</code> &rarr; <code>Masked Self-Attention</code>)</li>
              <li><b>สาย B: ResMLP</b><br/>จับสแลงและคำสะกดผิด (<code>Dual TF-IDF 20,000</code> &rarr; <code>Residual MLP + Skip</code>)</li>
              <li><b>สายรวม: Gated Fusion</b><br/>ถ่วงน้ำหนักอัตโนมัติ <code>z_fused = g·z_seq + (1−g)·z_lex</code></li>
            </ul>
          </div>
        </div>
      </div>
      <div class="takeaway anim" style="--d:3">
        <b>สรุป:</b> 2 สายช่วยเติมเต็มและเปิดดูเหตุผลได้
      </div>
    </section>

    <!-- SLIDE 6: 8-MODEL PROTOCOL -->
    <section class="slide">
      <div class="slide-head anim" style="--d:0">
        <div class="head-left">
          <div class="mascot-mini">{SVG_MASCOT_BADGES["gate"]}</div>
          <div class="title-stack">
            <span class="eyebrow">Deep Learning ปะทะ Machine Learning บนสนามเดียวกัน</span>
            <h2 class="slide-title">กติกาการทดลอง 8 โมเดล</h2>
          </div>
        </div>
      </div>
      <div class="slide-body">
        <div class="split">
          <div class="card anim" style="--d:1" style="padding:20px 24px;">
            <div style="font-size:clamp(46px, 5.5vw, 72px); font-weight:700; color:var(--coral); line-height:1;">8</div>
            <h3 style="font-size:clamp(18px, 1.8vw, 25px); color:var(--text); margin-top:4px;">โมเดลทั้งหมด<br/><span style="font-weight:600; color:var(--navy);">DL 4 รุ่น vs ML 4 รุ่น</span></h3>
            <div style="font-size:clamp(11.5px, 1.05vw, 14px); color:var(--muted); line-height:1.65; margin-top:6px;">
              <div><b>DL:</b> ThaiSentiFusionNet &bull; TextCNN &bull; BiLSTM &bull; Subword-Lexical Residual MLP</div>
              <div><b>ML:</b> Logistic Regression &bull; LinearSVC &bull; Multinomial Naive Bayes &bull; Random Forest</div>
            </div>
            <div style="margin-top:8px; padding-top:8px; border-top:1.5px dashed var(--border); font-size:clamp(13px, 1.2vw, 16px); font-weight:600; color:var(--text);">
              Seed 42 &bull; CosineLR &bull; EarlyStopping<br/>
              <span style="color:var(--teal);">รันบน PyTorch MPS</span>
            </div>
          </div>
          <div class="anim" style="--d:2; display:flex; align-items:center; justify-content:center;">
            {SVG_SCALE_8MODELS}
          </div>
        </div>
      </div>
      <div class="takeaway anim" style="--d:3">
        <b>สรุป:</b> ประชัน 8 โมเดลบนมาตรฐานเดียวกัน
      </div>
    </section>

    <!-- SLIDE 7: TRAINING CURVES & ABLATION -->
    <section class="slide">
      <div class="slide-head anim" style="--d:0">
        <div class="head-left">
          <div class="mascot-mini">{SVG_MASCOT_BADGES["curves"]}</div>
          <div class="title-stack">
            <span class="eyebrow">Learning Curves &amp; Gate Behavior</span>
            <h2 class="slide-title">กราฟเรียนรู้ &amp; Ablation</h2>
          </div>
        </div>
      </div>
      <div class="slide-body">
        <div class="split">
          <div class="fig-card anim" style="--d:1" onclick="zoomImg(this)">
            <img src="{img_curves}" alt="Training Curves"/>
            <div class="fig-hint" style="color:var(--coral); font-size:clamp(11px, 1vw, 13.5px);">★ Epoch 5 &nbsp;·&nbsp; คลิกที่ภาพเพื่อขยาย</div>
          </div>
          <div class="card anim" style="--d:2">
            <ul class="explain-list" style="gap:15px;">
              <li><b>Val Macro-F1 สูงสุด {fusion['best_val_macro_f1']:.4f}</b><br/>Accuracy <b>{fusion['best_val_acc']*100:.2f}%</b></li>
              <li><b>นิ่งที่สุดที่ Epoch 5</b><br/>และดีกว่ารุ่นสายเดี่ยว</li>
              <li><b>ค่า Gate เฉลี่ย {gate['mean_gate_seq_weight']:.4f}</b><br/>รีวิวสั้น (&le;10 คำ) g = {gate['short_reviews_le10_mean_gate']:.4f} &bull; รีวิวยาว (&gt;10 คำ) g = {gate['long_reviews_gt10_mean_gate']:.4f}</li>
            </ul>
          </div>
        </div>
      </div>
      <div class="takeaway anim" style="--d:3">
        <b>สรุป:</b> พิสูจน์ว่า Gated Fusion ปรับน้ำหนักตามความยาวได้จริง
      </div>
    </section>

    <!-- SLIDE 8: ATTENTION EXAMPLE & STORE CRM -->
    <section class="slide">
      <div class="slide-head anim" style="--d:0">
        <div class="head-left">
          <div class="mascot-mini">{SVG_MASCOT_BADGES["crm"]}</div>
          <div class="title-stack">
            <span class="eyebrow">Explainable Attention &amp; E-Commerce CRM</span>
            <h2 class="slide-title">ตัวอย่าง Attention &amp; ระบบร้านค้า</h2>
          </div>
        </div>
      </div>
      <div class="slide-body" style="gap:14px;">
        <div style="display:grid; grid-template-columns: 1.25fr 0.9fr; gap:16px; align-items:center;" class="anim" style="--d:1">
          <div class="card" style="background: var(--navy); border-color: var(--navy); color: #FFFDF9; padding:22px 24px; border-radius:18px;">
            <h3 style="color: #FFFDF9; font-size: clamp(17px, 1.8vw, 24px); line-height:1.35;">“พ่อค้าให้คำแนะนำดีแต่ขนส่งตุ่ยดุ๋ยจัด”</h3>
            <p style="font-size: clamp(12.5px, 1.2vw, 15.5px); color: #FFE8C8; font-weight: 600; margin-top: 8px;">
              ดี 22.3% &nbsp;&middot;&nbsp; คำแนะนำ 19.9% &nbsp;&middot;&nbsp; แต่ 15.8% &nbsp;&middot;&nbsp; ขนส่ง 8.7% &nbsp;&middot;&nbsp; ตุ่ย/ดุ๋ย 5.6%
            </p>
          </div>
          <div style="height:clamp(130px, 17vw, 185px); display:flex; align-items:center; justify-content:center;">
            {SVG_STORE_CRM}
          </div>
        </div>
        <div class="grid-4 anim" style="--d:2">
          <div class="card" style="background:#A3CFC4; border-color:#8EC2B5; text-align:center; align-items:center; padding:18px 12px;">
            <div style="font-size:clamp(18px, 1.8vw, 24px); font-weight:700; color:#2B211B;">บวก 65</div>
          </div>
          <div class="card" style="background:#EB8C75; border-color:#DF7A61; text-align:center; align-items:center; padding:18px 12px;">
            <div style="font-size:clamp(18px, 1.8vw, 24px); font-weight:700; color:#2B211B;">ลบ 65</div>
          </div>
          <div class="card" style="background:#E6BC6A; border-color:#D8AC56; text-align:center; align-items:center; padding:18px 12px;">
            <div style="font-size:clamp(18px, 1.8vw, 24px); font-weight:700; color:#2B211B;">ก่ำกึ่ง 60</div>
          </div>
          <div class="card" style="background:#EAE0D2; border-color:#D9CCB9; text-align:center; align-items:center; padding:18px 12px;">
            <div style="font-size:clamp(18px, 1.8vw, 24px); font-weight:700; color:#2B211B;">กลาง 50</div>
          </div>
        </div>
      </div>
      <div class="takeaway anim" style="--d:3">
        <b>สรุป:</b> ตีความเหตุผลได้และนำไปใช้จริงได้
      </div>
    </section>

    <!-- SLIDE 9: BENCHMARK TEST SET -->
    <section class="slide">
      <div class="slide-head anim" style="--d:0">
        <div class="head-left">
          <div class="mascot-mini">{SVG_MASCOT_BADGES["benchmark"]}</div>
          <div class="title-stack">
            <span class="eyebrow">Official Wisesight Test Benchmark</span>
            <h2 class="slide-title">ผล Benchmark Test Set 2,617 รีวิว</h2>
          </div>
        </div>
      </div>
      <div class="slide-body">
        <div class="split">
          <div class="fig-card anim" style="--d:1" onclick="zoomImg(this)">
            <img src="{img_cmp}" alt="Model Comparison"/>
            <div class="fig-hint">คลิกที่ภาพเพื่อขยาย · ผลเปรียบเทียบ 8 โมเดลบน Official Wisesight Test Set</div>
          </div>
          <div class="card anim" style="--d:2">
            <ul class="explain-list" style="gap:14px;">
              <li><b>TextCNN F1 {cnn['macro_f1']:.4f}</b><br/>ResMLP <b>{lex_mlp['macro_f1']:.4f}</b></li>
              <li><b>Fusion F1 {fusion['macro_f1']:.4f}</b> (Acc {fusion['accuracy']*100:.2f}%)<br/><b>{fusion['inference_ms_per_1000']:.1f} ms / 1k รีวิว</b></li>
              <li><b>BiLSTM F1 {lstm['macro_f1']:.4f}</b></li>
              <li><b>LinearSVC Accuracy {svc_base['accuracy']*100:.2f}%</b><br/>แต่ Positive Recall เพียง <b>33.05%</b></li>
            </ul>
          </div>
        </div>
      </div>
      <div class="takeaway anim" style="--d:3">
        <b>สรุป:</b> รายงาน Macro-F1 อย่างตรงไปตรงมา ไม่ลวงด้วย Accuracy
      </div>
    </section>

    <!-- SLIDE 10: CONFUSION MATRIX -->
    <section class="slide">
      <div class="slide-head anim" style="--d:0">
        <div class="head-left">
          <div class="mascot-mini">{SVG_MASCOT_BADGES["detective"]}</div>
          <div class="title-stack">
            <span class="eyebrow">Confusion Matrix &amp; Error Analysis</span>
            <h2 class="slide-title">เจาะลึก Confusion Matrix</h2>
          </div>
        </div>
      </div>
      <div class="slide-body">
        <div class="split">
          <div class="fig-card anim" style="--d:1" onclick="zoomImg(this)">
            <img src="{img_cm}" alt="Confusion Matrices"/>
            <div class="fig-hint">คลิกที่ภาพเพื่อขยาย · ซ้าย: Baseline LR vs ขวา: ThaiSentiFusionNet</div>
          </div>
          <div class="card anim" style="--d:2">
            <ul class="explain-list" style="gap:15px;">
              <li><b>Neutral &rarr; Positive</b><br/><b>304 เหลือ 152 เคส</b> — ลดลงครึ่งหนึ่ง</li>
              <li><b>Neutral Recall 78.2%</b></li>
              <li><b>พลาดมากที่สุด: Positive &rarr; Neutral</b><br/><b>218 เคส</b> จากผิดทั้งหมด <b>{data['error_analysis']['total_errors_fusion']} เคส</b></li>
            </ul>
          </div>
        </div>
      </div>
      <div class="takeaway anim" style="--d:3">
        <b>สรุป:</b> เข้าใจข้อจำกัดจริงเพื่อพัฒนาต่อ
      </div>
    </section>

    <!-- SLIDE 11: CONCLUSION -->
    <section class="slide">
      <div class="slide-head anim" style="--d:0">
        <div class="head-left">
          <div class="mascot-mini">{SVG_MASCOT_BADGES["bye"]}</div>
          <div class="title-stack">
            <span class="eyebrow">Conclusion &amp; Limitations</span>
            <h2 class="slide-title">บทสรุป</h2>
          </div>
        </div>
      </div>
      <div class="slide-body">
        <div style="display:grid; grid-template-columns: 1.45fr 0.55fr; gap:14px; align-items:center; height:100%;">
          <div style="display:flex; flex-direction:column; gap:10px;">
            <div class="card teal-tint anim" style="--d:1; padding:10px 14px;">
              <h3>สิ่งที่ทำสำเร็จ (Key Achievements)</h3>
              <ul class="explain-list" style="gap:5px;">
                <li><b>สถาปัตยกรรมสองแขนง:</b> ออกแบบ ThaiSentiFusionNet รวม BiGRU + Attention (จับลำดับคำ) กับ Char/Word TF-IDF ResMLP (ทนคำสแลง/สะกดเพี้ยน) ผ่าน Gated Fusion</li>
                <li><b>ผลลัพธ์ค่า ML :</b> ทำคะแนน Val Macro-F1 สูงสุดในกลุ่ม (0.6866 ที่ Epoch 5) และชนะ Logistic Regression เดิมบนชุด Test +2.83% Accuracy (71.53% vs 68.70%) พร้อมลดความผิดพลาด &ldquo;กลาง &rarr; บวก&rdquo; ลงครึ่งหนึ่ง (304 &rarr; 152 เคส)</li>
                <li><b>ใช้งานจริงได้:</b> เชื่อมผลโมเดลสู่แอป Streamlit CRM เสริมคลังคำสแลงแบบ Gen Z แยกอนุประโยค ก่ำกึ่ง (ผสม) และจัดลำดับความเร่งด่วนอัตโนมัติ (Latency 134.3 ms / 1,000 รีวิว)</li>
              </ul>
            </div>
            <div class="card coral-tint anim" style="--d:2; padding:10px 14px;">
              <h3>ข้อจำกัดที่ค้นพบจริง (Honest Limitations)</h3>
              <ul class="explain-list" style="gap:5px;">
                <li><b>คำนอกคลังศัพท์ (OOV):</b> Embedding ถูกฝึกจากศูนย์บน Train 20,013 ข้อความ ทำให้คำใหม่หรือคำทับศัพท์ยังตัดคำผิดพลาดบ้าง</li>
                <li><b>สัญญาณอารมณ์ที่หายไป:</b> ขั้นตอน <code>clean_text</code> ลบอีโมจิออก และประโยคสุภาพแฝงประชด (เช่น &ldquo;ขอบคุณครับ&rdquo;) ยังทำให้โมเดลสับสน (บวก &rarr; กลาง 218 เคส)</li>
                <li><b>ช่องว่างของยุคภาษา (Domain Shift):</b> ข้อมูลฝึกหลักมาจาก Wisesight (2019) ต่างจากภาษารีวิว E-Commerce Gen Z ยุคปัจจุบัน</li>
              </ul>
            </div>
          </div>
          <div class="anim" style="--d:2; height:clamp(160px, 21vw, 240px); display:flex; align-items:center; justify-content:center;">
            {SVG_COVER_HERO}
          </div>
        </div>
      </div>
      <div class="takeaway anim" style="--d:3" style="background: #EB8C75; border-color: #DF7A61; border-left-width: 1.5px; text-align:center;">
        <div style="text-align:center; font-weight:700; color:#FFFDF9; font-size:clamp(14px, 1.35vw, 18px);">Thank You !</div>
      </div>
    </section>

  </div>
</div>

<!-- Controls -->
<div class="controls">
  <button onclick="prevSlide()" title="ก่อนหน้า (Left Arrow)">&larr; ก่อนหน้า</button>
  <span class="counter" id="counter">1 / 11</span>
  <button onclick="nextSlide()" title="ถัดไป (Right Arrow / Space)">ถัดไป &rarr;</button>
  <select id="transSelect" onchange="changeTransition(this.value)" title="รูปแบบการเปลี่ยนสไลด์">
    <option value="slide">Transition: Match &amp; Slide</option>
    <option value="dissolve">Transition: Smooth Dissolve</option>
    <option value="zoom">Transition: Zoom Flow</option>
  </select>
  <button onclick="toggleFullscreen()" title="เต็มจอ (F)">เต็มจอ (F)</button>
</div>

<!-- Image Zoom Modal -->
<div class="modal" id="imgModal" onclick="this.classList.remove('open')">
  <img id="modalImg" src="" alt="Zoomed Figure"/>
</div>

<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  const deck = document.getElementById('deck');
  const progress = document.getElementById('progress');
  const counter = document.getElementById('counter');
  let cur = 0;

  function render() {{
    slides.forEach((s, i) => {{
      s.classList.remove('active', 'prev-slide');
      if (i === cur) s.classList.add('active');
      else if (i < cur) s.classList.add('prev-slide');
    }});
    counter.textContent = `${{cur + 1}} / ${{slides.length}}`;
    progress.style.width = `${{((cur + 1) / slides.length) * 100}}%`;
  }}

  function nextSlide() {{ if (cur < slides.length - 1) {{ cur++; render(); }} }}
  function prevSlide() {{ if (cur > 0) {{ cur--; render(); }} }}
  function changeTransition(mode) {{ deck.setAttribute('data-transition', mode); }}
  function toggleFullscreen() {{
    if (!document.fullscreenElement) document.documentElement.requestFullscreen();
    else document.exitFullscreen();
  }}
  function zoomImg(card) {{
    const img = card.querySelector('img');
    if (!img) return;
    document.getElementById('modalImg').src = img.src;
    document.getElementById('imgModal').classList.add('open');
  }}

  document.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); nextSlide(); }}
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); prevSlide(); }}
    else if (e.key === 'f' || e.key === 'F') toggleFullscreen();
    else if (e.key === 'Escape') document.getElementById('imgModal').classList.remove('open');
  }});

  render();
</script>
</body>
</html>
"""

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_content)
    print("Saved Warm Cream Animated HTML Slides:", OUT_HTML)


if __name__ == "__main__":
    main()

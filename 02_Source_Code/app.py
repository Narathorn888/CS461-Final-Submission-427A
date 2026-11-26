import os
import sys
import time

# Ensure project root is in Python path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import streamlit as st
import streamlit.components.v1 as components
from string import Template
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split

# Internal modules
from src.preprocessor import (
    clean_text,
    tokenize_thai,
    preprocess_for_display,
    extract_top_keywords,
)
from src.model import (
    load_trained_model,
    load_metrics,
    predict_single,
    predict_batch,
    analyze_comment,
    analyze_batch,
    train_and_evaluate,
    SUPPORTED_MODEL_TYPES,
)
from src.issue_classifier import classify_crm_issue, determine_crm_priority
from src.data_loader import load_train_data, load_test_data, load_sample_data, get_dataset_overview

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Thai Review Sentiment & CRM Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# Theme State & Palette (Pastel macOS Liquid Glass — Light / Dark)
# ---------------------------------------------------------
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False

is_dark = st.session_state["dark_mode"]

ACCENT = "#8E8CF5"

if is_dark:
    T = {
        "app_bg": (
            "radial-gradient(at 8% 10%, rgba(139,92,246,0.35) 0px, transparent 45%), "
            "radial-gradient(at 92% 6%, rgba(236,72,153,0.25) 0px, transparent 45%), "
            "radial-gradient(at 88% 92%, rgba(56,189,248,0.22) 0px, transparent 50%), "
            "radial-gradient(at 6% 94%, rgba(52,211,153,0.18) 0px, transparent 48%), "
            "radial-gradient(at 50% 45%, rgba(251,146,60,0.10) 0px, transparent 55%), "
            "linear-gradient(135deg, #0D0B1E 0%, #15112B 50%, #0B1424 100%)"
        ),
        "header_bg": "rgba(16,13,34,0.45)",
        "hairline": "rgba(255,255,255,0.08)",
        "hairline_strong": "rgba(196,181,253,0.35)",
        "text_primary": "#F4F2FF",
        "text_secondary": "#D3CFEE",
        "text_muted": "#A09CC4",
        "text_subtle": "#BDB8DE",
        "sidebar_bg": "rgba(20,17,40,0.55)",
        "sidebar_border": "rgba(255,255,255,0.08)",
        "card_bg": "rgba(44,38,80,0.42)",
        "card_border": "rgba(255,255,255,0.12)",
        "card_hover_border": "rgba(255,255,255,0.28)",
        "card_shadow": "0 16px 40px -18px rgba(0,0,0,0.65), inset 0 1px 0 rgba(255,255,255,0.10)",
        "card_shadow_hover": "0 26px 56px -20px rgba(139,120,255,0.45), inset 0 1px 0 rgba(255,255,255,0.16)",
        "soft_shadow": "0 12px 34px -18px rgba(0,0,0,0.6)",
        "sheen": "rgba(255,255,255,0.10)",
        "spot": "rgba(196,181,253,0.20)",
        "hero_bg": "linear-gradient(135deg, rgba(60,52,110,0.55) 0%, rgba(26,22,52,0.45) 100%)",
        "hero_border": "rgba(255,255,255,0.14)",
        "hero_shadow": "0 30px 70px -30px rgba(0,0,0,0.75), inset 0 1px 0 rgba(255,255,255,0.12)",
        "hero_badge_bg": "rgba(196,181,253,0.14)",
        "hero_badge_color": "#D9D4FF",
        "hero_badge_border": "rgba(196,181,253,0.30)",
        "title_grad": "linear-gradient(120deg, #EDEBFF 0%, #F5C6E6 50%, #FFD6BF 100%)",
        "orb_opacity": "0.55",
        "chip_bg": "rgba(255,255,255,0.06)",
        "btn_bg": "rgba(255,255,255,0.07)",
        "btn_hover_bg": "rgba(255,255,255,0.14)",
        "btn_border": "rgba(255,255,255,0.14)",
        "btn_hover_border": "rgba(196,181,253,0.45)",
        "btn_shadow": "0 8px 22px -12px rgba(0,0,0,0.6), inset 0 1px 0 rgba(255,255,255,0.10)",
        "btn_shadow_hover": "0 14px 32px -12px rgba(165,150,255,0.45), inset 0 1px 0 rgba(255,255,255,0.18)",
        "primary_border": "rgba(255,255,255,0.35)",
        "tab_list_bg": "rgba(255,255,255,0.05)",
        "tab_list_border": "rgba(255,255,255,0.10)",
        "tab_color": "#A09CC4",
        "tab_hover_bg": "rgba(255,255,255,0.06)",
        "tab_active_bg": "rgba(196,181,253,0.18)",
        "tab_active_border": "rgba(196,181,253,0.40)",
        "sent_pos_bg": "linear-gradient(135deg, rgba(76,201,160,0.22), rgba(44,38,80,0.35))",
        "sent_pos_border": "rgba(110,231,183,0.35)",
        "sent_pos_title": "#86EFC1",
        "sent_neu_bg": "linear-gradient(135deg, rgba(242,182,90,0.22), rgba(44,38,80,0.35))",
        "sent_neu_border": "rgba(253,224,138,0.35)",
        "sent_neu_title": "#FCD98A",
        "sent_neg_bg": "linear-gradient(135deg, rgba(240,122,142,0.22), rgba(44,38,80,0.35))",
        "sent_neg_border": "rgba(252,165,180,0.38)",
        "sent_neg_title": "#F9A8B8",
        "sent_mix_bg": "linear-gradient(135deg, rgba(155,135,245,0.24), rgba(44,38,80,0.35))",
        "sent_mix_border": "rgba(196,181,253,0.42)",
        "sent_mix_title": "#C4B5FD",
        "crm_bg": "rgba(44,38,80,0.42)",
        "input_bg": "rgba(20,17,40,0.55)",
        "input_border": "rgba(255,255,255,0.14)",
        "focus_ring": "rgba(165,150,255,0.30)",
        "dropzone_border": "rgba(196,181,253,0.35)",
        "exp_bg": "rgba(30,26,58,0.45)",
        "exp_summary_bg": "rgba(44,38,80,0.45)",
        "exp_summary_hover": "rgba(60,52,110,0.55)",
        "exp_chevron": "#A09CC4",
        "exp_chevron_open": "#C4B5FD",
        "kpi_sub": "#86EFC1",
        "chart_grid": "rgba(255,255,255,0.08)",
        "chart_tick": "#BDB8DE",
        "divider_color": "rgba(196,181,253,0.20)",
        "code_bg": "rgba(13,11,30,0.70)",
        "scroll_thumb": "rgba(196,181,253,0.25)",
        "selection": "rgba(196,181,253,0.35)",
        "cursor_glow": "rgba(167,139,250,0.22)",
        "glow_blend": "screen",
        "accent": "#A5A3FF",
        "color_scheme": "dark",
        "popover_bg": "#1D183C",
        "popover_border": "rgba(196,181,253,0.34)",
        "popover_hover_bg": "#362E6B",
        "popover_text": "#F4F2FF",
        "popover_hover_text": "#FFFFFF",
    }
else:
    T = {
        "app_bg": (
            "radial-gradient(at 8% 10%, rgba(196,181,253,0.60) 0px, transparent 42%), "
            "radial-gradient(at 92% 6%, rgba(249,168,212,0.50) 0px, transparent 42%), "
            "radial-gradient(at 88% 92%, rgba(147,197,253,0.50) 0px, transparent 48%), "
            "radial-gradient(at 6% 94%, rgba(167,243,208,0.50) 0px, transparent 46%), "
            "radial-gradient(at 50% 45%, rgba(254,215,170,0.30) 0px, transparent 55%), "
            "linear-gradient(135deg, #F7F5FF 0%, #FFF5FA 45%, #F2F8FF 100%)"
        ),
        "header_bg": "rgba(255,255,255,0.38)",
        "hairline": "rgba(255,255,255,0.60)",
        "hairline_strong": "rgba(142,140,245,0.35)",
        "text_primary": "#1F2340",
        "text_secondary": "#3F4566",
        "text_muted": "#7A7F9E",
        "text_subtle": "#5B6185",
        "sidebar_bg": "rgba(255,255,255,0.42)",
        "sidebar_border": "rgba(255,255,255,0.70)",
        "card_bg": "rgba(255,255,255,0.55)",
        "card_border": "rgba(255,255,255,0.78)",
        "card_hover_border": "rgba(255,255,255,0.98)",
        "card_shadow": "0 12px 32px -14px rgba(76,70,140,0.22), 0 2px 6px rgba(76,70,140,0.05), inset 0 1px 0 rgba(255,255,255,0.95)",
        "card_shadow_hover": "0 22px 48px -18px rgba(110,96,200,0.35), 0 4px 12px rgba(76,70,140,0.08), inset 0 1px 0 rgba(255,255,255,1)",
        "soft_shadow": "0 10px 30px -16px rgba(76,70,140,0.25)",
        "sheen": "rgba(255,255,255,0.65)",
        "spot": "rgba(255,255,255,0.75)",
        "hero_bg": "linear-gradient(135deg, rgba(255,255,255,0.75) 0%, rgba(255,255,255,0.40) 100%)",
        "hero_border": "rgba(255,255,255,0.85)",
        "hero_shadow": "0 30px 60px -28px rgba(110,96,200,0.40), 0 6px 18px rgba(76,70,140,0.06), inset 0 1px 0 rgba(255,255,255,1)",
        "hero_badge_bg": "rgba(255,255,255,0.65)",
        "hero_badge_color": "#5A55C8",
        "hero_badge_border": "rgba(142,140,245,0.30)",
        "title_grad": "linear-gradient(120deg, #3B3A8F 0%, #7A4FB0 45%, #C2577A 100%)",
        "orb_opacity": "0.9",
        "chip_bg": "rgba(255,255,255,0.55)",
        "btn_bg": "rgba(255,255,255,0.60)",
        "btn_hover_bg": "rgba(255,255,255,0.85)",
        "btn_border": "rgba(255,255,255,0.85)",
        "btn_hover_border": "rgba(142,140,245,0.45)",
        "btn_shadow": "0 6px 18px -10px rgba(76,70,140,0.35), inset 0 1px 0 rgba(255,255,255,0.95)",
        "btn_shadow_hover": "0 14px 30px -12px rgba(142,140,245,0.55), inset 0 1px 0 rgba(255,255,255,1)",
        "primary_border": "rgba(255,255,255,0.85)",
        "tab_list_bg": "rgba(255,255,255,0.40)",
        "tab_list_border": "rgba(255,255,255,0.75)",
        "tab_color": "#5B6185",
        "tab_hover_bg": "rgba(255,255,255,0.45)",
        "tab_active_bg": "rgba(255,255,255,0.92)",
        "tab_active_border": "rgba(255,255,255,1)",
        "sent_pos_bg": "linear-gradient(135deg, rgba(167,243,208,0.45), rgba(255,255,255,0.50))",
        "sent_pos_border": "rgba(110,215,170,0.60)",
        "sent_pos_title": "#2E9C76",
        "sent_neu_bg": "linear-gradient(135deg, rgba(253,230,138,0.45), rgba(255,255,255,0.50))",
        "sent_neu_border": "rgba(240,200,110,0.65)",
        "sent_neu_title": "#B7801F",
        "sent_neg_bg": "linear-gradient(135deg, rgba(254,202,202,0.55), rgba(255,255,255,0.50))",
        "sent_neg_border": "rgba(240,140,155,0.60)",
        "sent_neg_title": "#D2566B",
        "sent_mix_bg": "linear-gradient(135deg, rgba(221,214,254,0.60), rgba(255,255,255,0.52))",
        "sent_mix_border": "rgba(155,135,245,0.55)",
        "sent_mix_title": "#7C65E8",
        "crm_bg": "rgba(255,255,255,0.55)",
        "input_bg": "rgba(255,255,255,0.62)",
        "input_border": "rgba(255,255,255,0.90)",
        "focus_ring": "rgba(165,180,252,0.35)",
        "dropzone_border": "rgba(142,140,245,0.40)",
        "exp_bg": "rgba(255,255,255,0.45)",
        "exp_summary_bg": "rgba(255,255,255,0.55)",
        "exp_summary_hover": "rgba(255,255,255,0.80)",
        "exp_chevron": "#7A7F9E",
        "exp_chevron_open": "#8E8CF5",
        "kpi_sub": "#2E9C76",
        "chart_grid": "rgba(76,70,140,0.08)",
        "chart_tick": "#5B6185",
        "divider_color": "rgba(142,140,245,0.25)",
        "code_bg": "rgba(255,255,255,0.60)",
        "scroll_thumb": "rgba(142,140,245,0.35)",
        "selection": "rgba(196,181,253,0.45)",
        "cursor_glow": "rgba(196,181,253,0.26)",
        "glow_blend": "multiply",
        "accent": ACCENT,
        "color_scheme": "light",
        "popover_bg": "#FFFFFF",
        "popover_border": "rgba(142,140,245,0.28)",
        "popover_hover_bg": "#ECEBFF",
        "popover_text": "#1F2340",
        "popover_hover_text": "#1F2340",
    }

T["font_family"] = "'Sukhumvit Set', 'SukhumvitSet-Text', 'Prompt', -apple-system, BlinkMacSystemFont, sans-serif"
T["plotly_font"] = "Sukhumvit Set, Prompt, sans-serif"

LIQUID_GLASS_CSS = Template("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Prompt:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200" rel="stylesheet">

<style>
    :root {
        --lg-accent: ${accent};
        --lg-glow: ${cursor_glow};
        --lg-spot: ${spot};
        --lg-ease: cubic-bezier(0.22, 1, 0.36, 1);
    }
    html, body { color-scheme: ${color_scheme} !important; }

    /* ---------- Typography ---------- */
    html, body, .stApp, .stMarkdown, .stText, p, h1, h2, h3, h4, h5, h6, input, textarea {
        font-family: ${font_family} !important;
    }
    h1, h2, h3, h4, h5 { color: ${text_primary} !important; font-weight: 700 !important; letter-spacing: -0.01em; }
    strong, b { font-weight: 700 !important; }
    [data-testid="stWidgetLabel"] p { font-weight: 600 !important; }
    [data-testid="stExpander"] details summary p { font-weight: 600 !important; }
    ::selection { background: ${selection}; }

    /* Keep Streamlit Material icons intact */
    [data-testid="stIconMaterial"], [class*="material-symbols"], [class*="material-icons"] {
        font-family: "Material Symbols Rounded", "Material Symbols Outlined", "Material Icons" !important;
        font-weight: normal !important; font-style: normal !important; line-height: 1 !important;
        letter-spacing: normal !important; text-transform: none !important; white-space: nowrap !important;
        direction: ltr !important; font-feature-settings: 'liga' 1, 'rlig' 1 !important;
        -webkit-font-feature-settings: 'liga', 'rlig' !important; -webkit-font-smoothing: antialiased !important;
    }
    code, pre { font-family: 'JetBrains Mono', monospace !important; }

    /* ---------- Animated Pastel Aurora Canvas ---------- */
    .stApp {
        background: ${app_bg} !important;
        background-size: 180% 180% !important;
        background-attachment: fixed !important;
        animation: lgAurora 32s ease-in-out infinite alternate;
        color: ${text_primary} !important;
    }
    @keyframes lgAurora {
        0%   { background-position: 0% 0%; }
        50%  { background-position: 100% 55%; }
        100% { background-position: 35% 100%; }
    }
    [data-testid="stHeader"] {
        background: ${header_bg} !important;
        backdrop-filter: blur(18px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(18px) saturate(180%) !important;
        border-bottom: 1px solid ${hairline};
    }
    .main .block-container, [data-testid="stMainBlockContainer"] {
        padding-top: 3.8rem !important;
        padding-bottom: 3rem;
        padding-left: 2.5rem !important;
        padding-right: 2.5rem !important;
        max-width: 100% !important;
    }

    /* ---------- Full-screen layout: hide sidebar & merge info into Hero ---------- */
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapseButton"] {
        display: none !important;
    }
    .hero-top-grid {
        display: grid;
        grid-template-columns: minmax(0, 1.35fr) minmax(300px, 1fr);
        gap: 20px;
        align-items: center;
    }
    @media (max-width: 960px) {
        .hero-top-grid { grid-template-columns: 1fr; }
    }
    .hero-brand-row { display: flex; align-items: center; gap: 14px; margin-bottom: 12px; }
    .hero-logo-box {
        background: linear-gradient(135deg, #B9B4FF 0%, #F9A8D4 100%);
        width: 50px; height: 50px; border-radius: 15px; flex-shrink: 0;
        display: flex; align-items: center; justify-content: center;
        font-size: 24px; color: #FFFFFF;
        box-shadow: 0 8px 18px rgba(142,140,245,0.38);
    }
    .hero-status-pill {
        display: inline-flex; align-items: center; flex-wrap: wrap; gap: 8px;
        background: ${chip_bg}; border: 1px solid ${card_border};
        border-radius: 999px; padding: 6px 14px; font-size: 12.5px;
        color: ${text_secondary}; backdrop-filter: blur(14px);
        margin-bottom: 12px;
    }
    .hero-howto-card {
        background: ${chip_bg};
        border: 1px solid ${card_border};
        border-radius: 20px;
        padding: 15px 18px;
        backdrop-filter: blur(16px);
        box-shadow: inset 0 1px 0 ${sheen};
    }
    .hero-howto-title {
        font-size: 13.5px; font-weight: 700; color: ${text_primary};
        margin-bottom: 8px; display: flex; align-items: center; gap: 6px;
    }
    .hero-howto-list {
        font-size: 13px; line-height: 1.75; color: ${text_secondary};
    }
    .hero-howto-foot {
        font-size: 11.5px; color: ${text_muted};
        margin-top: 8px; padding-top: 8px;
        border-top: 1px solid ${hairline};
        line-height: 1.5;
    }

    /* ---------- Shared glass + spotlight ---------- */
    .kpi-card, .crm-box, .sentiment-card, .hero-container {
        --mx: 50%; --my: 50%;
        position: relative; overflow: hidden; isolation: isolate;
    }
    .kpi-card::before, .crm-box::before, .sentiment-card::before, .hero-container::before {
        content: ""; position: absolute; inset: 0; border-radius: inherit; pointer-events: none; z-index: -1;
        background: linear-gradient(180deg, ${sheen} 0%, transparent 42%);
    }
    .kpi-card::after, .crm-box::after, .sentiment-card::after, .hero-container::after {
        content: ""; position: absolute; inset: 0; border-radius: inherit; pointer-events: none;
        background: radial-gradient(380px circle at var(--mx) var(--my), var(--lg-spot), transparent 45%);
        opacity: 0; transition: opacity .35s ease;
    }
    .kpi-card:hover::after, .crm-box:hover::after, .sentiment-card:hover::after, .hero-container:hover::after { opacity: 1; }

    @keyframes lgFadeUp {
        from { opacity: 0; transform: translateY(12px) scale(.985); filter: blur(4px); }
        to   { opacity: 1; transform: none; filter: none; }
    }
    @keyframes lgFloat {
        0%, 100% { transform: translate3d(0, 0, 0); }
        50%      { transform: translate3d(0, -14px, 0); }
    }
    @keyframes lgGradientFlow {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes lgPulse {
        0%   { box-shadow: 0 0 0 0 rgba(76,201,160,0.55); }
        70%  { box-shadow: 0 0 0 9px rgba(76,201,160,0); }
        100% { box-shadow: 0 0 0 0 rgba(76,201,160,0); }
    }
    @keyframes lgRipple { to { transform: scale(4); opacity: 0; } }
    .lg-pulse { animation: lgPulse 2.4s ease-out infinite; }

    /* ---------- Hero: macOS window ---------- */
    .hero-container {
        background: ${hero_bg} !important;
        backdrop-filter: blur(30px) saturate(190%);
        -webkit-backdrop-filter: blur(30px) saturate(190%);
        border: 1px solid ${hero_border};
        border-radius: 28px;
        padding: 18px 36px 30px;
        box-shadow: ${hero_shadow};
        margin-bottom: 26px;
        color: ${text_primary};
        transition: transform .6s var(--lg-ease), box-shadow .6s var(--lg-ease);
        animation: lgFadeUp .8s var(--lg-ease) both;
        will-change: transform;
    }
    .hero-container > *:not(.hero-orb) { position: relative; z-index: 1; }
    .hero-orb {
        position: absolute; border-radius: 50%; pointer-events: none; z-index: 0;
        opacity: ${orb_opacity}; animation: lgFloat 9s ease-in-out infinite;
        box-shadow: inset -8px -10px 24px rgba(120,100,200,0.18), inset 6px 8px 18px rgba(255,255,255,0.65);
    }
    .hero-orb.o1 {
        width: 230px; height: 230px; right: -50px; top: -70px;
        background: radial-gradient(circle at 32% 28%, rgba(255,255,255,0.95), rgba(196,181,253,0.80) 38%, rgba(249,168,212,0.45) 72%, rgba(249,168,212,0.10) 100%);
    }
    .hero-orb.o2 {
        width: 120px; height: 120px; right: 190px; bottom: -48px; animation-delay: -3s; animation-duration: 11s;
        background: radial-gradient(circle at 32% 28%, rgba(255,255,255,0.95), rgba(147,197,253,0.78) 45%, rgba(147,197,253,0.15) 100%);
    }
    .hero-orb.o3 {
        width: 64px; height: 64px; right: 120px; top: 96px; animation-delay: -6s; animation-duration: 7s;
        background: radial-gradient(circle at 32% 28%, #FFFFFF, rgba(167,243,208,0.85) 50%, rgba(167,243,208,0.15) 100%);
    }
    .mac-chrome { display: flex; align-items: center; gap: 8px; margin-bottom: 20px; }
    .mac-dot {
        width: 12px; height: 12px; border-radius: 50%; display: inline-block;
        box-shadow: inset 0 -1px 1px rgba(0,0,0,0.12), inset 0 1px 1px rgba(255,255,255,0.7);
        transition: transform .25s var(--lg-ease), filter .25s;
    }
    .mac-chrome:hover .mac-dot { transform: scale(1.15); filter: saturate(1.3); }
    .mac-dot.r { background: #FF9A8F; }
    .mac-dot.y { background: #FFD58A; }
    .mac-dot.g { background: #9EDDA8; }
    .mac-title { margin-left: 10px; font-size: 12.5px; color: ${text_muted}; font-weight: 500; letter-spacing: .3px; }
    .hero-badge {
        display: inline-flex; align-items: center; gap: 8px;
        background: ${hero_badge_bg}; color: ${hero_badge_color};
        border: 1px solid ${hero_badge_border};
        padding: 5px 14px; border-radius: 999px; font-size: 12.5px; font-weight: 500; margin-bottom: 14px;
        backdrop-filter: blur(12px);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.6);
    }
    .hero-badge .dot { width: 7px; height: 7px; border-radius: 50%; background: #4CC9A0; animation: lgPulse 2.4s ease-out infinite; }
    .hero-title {
        font-size: 30px; font-weight: 700 !important; line-height: 1.32; margin-bottom: 10px; max-width: 980px;
        background: ${title_grad};
        -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero-subtitle { font-size: 14.5px; color: ${text_subtle}; font-weight: 400; max-width: 880px; line-height: 1.7; }
    .hero-chips { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 18px; }
    .hero-chip {
        display: inline-flex; align-items: center; gap: 6px;
        padding: 7px 14px; border-radius: 999px; font-size: 12.5px; font-weight: 500;
        color: ${text_secondary}; background: ${chip_bg};
        border: 1px solid ${card_border};
        backdrop-filter: blur(14px);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.5), 0 4px 14px -8px rgba(76,70,140,0.3);
        transition: transform .35s var(--lg-ease), box-shadow .35s var(--lg-ease), background .3s;
        cursor: default;
    }
    .hero-chip:hover { transform: translateY(-2px); background: ${btn_hover_bg}; box-shadow: ${btn_shadow_hover}; }

    /* ---------- KPI cards ---------- */
    .kpi-card {
        background: ${card_bg} !important;
        backdrop-filter: blur(22px) saturate(180%);
        -webkit-backdrop-filter: blur(22px) saturate(180%);
        border: 1px solid ${card_border} !important;
        border-radius: 22px;
        padding: 22px 22px 20px;
        box-shadow: ${card_shadow};
        transition: transform .45s var(--lg-ease), box-shadow .45s var(--lg-ease), border-color .3s ease;
        height: 100%;
        animation: lgFadeUp .6s var(--lg-ease) both;
        will-change: transform;
    }
    .kpi-card:hover { transform: translateY(-4px); box-shadow: ${card_shadow_hover}; border-color: ${card_hover_border} !important; }
    .kpi-label { font-size: 12.5px; font-weight: 600; color: ${text_muted}; text-transform: uppercase; letter-spacing: 0.7px; margin-bottom: 8px; }
    .kpi-val { font-size: 34px; font-weight: 700 !important; color: ${text_primary}; line-height: 1.2; letter-spacing: -0.02em; }
    .kpi-sub { font-size: 12.5px; color: ${kpi_sub}; font-weight: 500; margin-top: 6px; }
    .kpi-sub.neutral { color: ${text_muted}; }

    /* ---------- Visual Hierarchy & Section Categorization ---------- */
    .lg-sec { margin: 18px 0 12px; display: flex; flex-direction: column; gap: 3px; }
    .lg-sec-head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .lg-tag {
        display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;
        text-transform: uppercase; padding: 3px 10px; border-radius: 999px;
        background: ${hero_badge_bg}; color: ${hero_badge_color}; border: 1px solid ${hero_badge_border};
    }
    .lg-tag.sec { background: ${chip_bg}; color: ${text_muted}; border: 1px solid ${card_border}; font-weight: 600; }
    .lg-sec-title { font-size: 18.5px; font-weight: 700 !important; color: ${text_primary}; line-height: 1.3; }
    .lg-sec-sub { font-size: 12.5px; color: ${text_muted}; margin-top: 1px; }
    .lg-summary-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 12px; margin: 14px 0 12px;
    }
    .lg-mini-box {
        background: ${chip_bg}; border: 1px solid ${card_border};
        border-radius: 14px; padding: 12px 14px;
    }
    .lg-mini-lbl { font-size: 11.5px; color: ${text_muted}; font-weight: 600; margin-bottom: 4px; }
    .lg-mini-val { font-size: 15px; font-weight: 700 !important; color: ${text_primary}; line-height: 1.35; }
    .lg-kw-chip {
        display: inline-block; padding: 2px 9px; border-radius: 999px;
        font-size: 12px; font-weight: 600; margin: 2px 4px 2px 0;
    }
    .lg-muted { font-size: 12.5px; color: ${text_muted}; line-height: 1.5; }

    /* ---------- Buttons: glass capsule + shine sweep + ripple ---------- */
    .stButton button, .stDownloadButton button {
        position: relative; overflow: hidden;
        background: ${btn_bg} !important;
        backdrop-filter: blur(18px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(18px) saturate(180%) !important;
        border: 1px solid ${btn_border} !important;
        border-radius: 18px !important;
        color: ${text_primary} !important;
        font-weight: 600 !important;
        padding: 0.58rem 1.25rem !important;
        box-shadow: ${btn_shadow} !important;
        transition: transform .35s var(--lg-ease), box-shadow .35s var(--lg-ease), background .3s ease, border-color .3s ease !important;
    }
    .stButton button p, .stButton button span, .stButton button div,
    .stDownloadButton button p, .stDownloadButton button span, .stDownloadButton button div {
        color: inherit !important; font-weight: inherit !important;
    }
    .stButton button::before, .stDownloadButton button::before {
        content: ""; position: absolute; top: 0; left: -130%; width: 55%; height: 100%; pointer-events: none;
        background: linear-gradient(110deg, transparent, rgba(255,255,255,0.55), transparent);
        transform: skewX(-20deg); transition: left .8s var(--lg-ease);
    }
    .stButton button:hover::before, .stDownloadButton button:hover::before { left: 150%; }
    .stButton button:hover, .stDownloadButton button:hover {
        transform: translateY(-2px) !important;
        background: ${btn_hover_bg} !important;
        border-color: ${btn_hover_border} !important;
        box-shadow: ${btn_shadow_hover} !important;
        color: ${text_primary} !important;
    }
    .stButton button:active, .stDownloadButton button:active { transform: translateY(0) scale(.97) !important; }
    .stButton button:focus-visible, .stDownloadButton button:focus-visible { box-shadow: 0 0 0 4px ${focus_ring} !important; }

    .stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {
        background: linear-gradient(120deg, #B9B4FF 0%, #DDB8F5 35%, #FBC2DD 65%, #FFD0B5 100%) !important;
        background-size: 220% 220% !important;
        animation: lgGradientFlow 9s ease infinite;
        border: 1px solid ${primary_border} !important;
        color: #2A2350 !important;
        font-weight: 700 !important;
        box-shadow: 0 12px 30px -12px rgba(142,140,245,0.70), inset 0 1px 0 rgba(255,255,255,0.85) !important;
    }
    .stButton button[kind="primary"]:hover, .stDownloadButton button[kind="primary"]:hover {
        color: #1E1946 !important;
        filter: saturate(1.12) brightness(1.03);
        box-shadow: 0 18px 40px -12px rgba(190,140,240,0.75), 0 0 0 4px ${focus_ring}, inset 0 1px 0 rgba(255,255,255,1) !important;
    }
    .lg-ripple {
        position: absolute; border-radius: 50%; pointer-events: none;
        width: 60px; height: 60px; margin: -30px 0 0 -30px;
        background: rgba(255,255,255,0.55); transform: scale(0);
        animation: lgRipple .7s ease-out forwards;
    }

    /* ---------- Tabs: macOS segmented control ---------- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: ${tab_list_bg} !important;
        backdrop-filter: blur(20px) saturate(180%);
        -webkit-backdrop-filter: blur(20px) saturate(180%);
        padding: 6px; border-radius: 20px;
        border: 1px solid ${tab_list_border};
        box-shadow: inset 0 1px 2px rgba(40,30,90,0.05), ${soft_shadow};
        margin-bottom: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px; border-radius: 14px; padding: 0 20px;
        font-size: 14px; font-weight: 600; color: ${tab_color};
        background: transparent; border: 1px solid transparent;
        transition: all .35s var(--lg-ease);
    }
    .stTabs [data-baseweb="tab"] p { color: inherit !important; font-weight: inherit !important; font-size: 14px !important; }
    .stTabs [data-baseweb="tab"]:hover { background: ${tab_hover_bg}; color: ${text_primary}; }
    .stTabs [aria-selected="true"] {
        background: ${tab_active_bg} !important;
        color: ${text_primary} !important;
        font-weight: 700 !important;
        border: 1px solid ${tab_active_border} !important;
        box-shadow: 0 8px 20px -10px rgba(90,80,170,0.40), inset 0 1px 0 rgba(255,255,255,0.85) !important;
    }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none !important; }

    /* ---------- Sentiment & CRM glass cards ---------- */
    .sentiment-card {
        border-radius: 22px; padding: 24px; margin-bottom: 18px;
        backdrop-filter: blur(22px) saturate(180%);
        -webkit-backdrop-filter: blur(22px) saturate(180%);
        box-shadow: ${card_shadow};
        transition: transform .45s var(--lg-ease), box-shadow .45s var(--lg-ease);
        animation: lgFadeUp .6s var(--lg-ease) both;
        will-change: transform;
    }
    .sentiment-card:hover { box-shadow: ${card_shadow_hover}; }
    .sentiment-card.pos { background: ${sent_pos_bg}; border: 1px solid ${sent_pos_border}; }
    .sentiment-card.neu { background: ${sent_neu_bg}; border: 1px solid ${sent_neu_border}; }
    .sentiment-card.neg { background: ${sent_neg_bg}; border: 1px solid ${sent_neg_border}; }
    .sentiment-card.mix { background: ${sent_mix_bg}; border: 1px solid ${sent_mix_border}; }
    .sentiment-title { font-size: 23px; font-weight: 700; display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
    .sentiment-title.pos { color: ${sent_pos_title}; }
    .sentiment-title.neu { color: ${sent_neu_title}; }
    .sentiment-title.neg { color: ${sent_neg_title}; }
    .sentiment-title.mix { color: ${sent_mix_title}; }

    .crm-box {
        background: ${crm_bg} !important;
        backdrop-filter: blur(22px) saturate(180%);
        -webkit-backdrop-filter: blur(22px) saturate(180%);
        border-radius: 22px; padding: 20px 24px;
        border: 1px solid ${card_border};
        box-shadow: ${card_shadow};
        margin-top: 14px;
        transition: box-shadow .45s var(--lg-ease), transform .45s var(--lg-ease);
        animation: lgFadeUp .6s var(--lg-ease) both;
    }
    .crm-box:hover { box-shadow: ${card_shadow_hover}; transform: translateY(-2px); }
    .crm-badge {
        display: inline-block; padding: 4px 12px; border-radius: 999px;
        font-size: 12.5px; font-weight: 600; margin-bottom: 8px;
        backdrop-filter: blur(10px);
    }

    /* ---------- Form controls ---------- */
    [data-baseweb="textarea"], [data-baseweb="input"], [data-baseweb="base-input"] {
        background: transparent !important; border-color: transparent !important;
    }
    .stTextArea textarea, .stTextInput input {
        background: ${input_bg} !important;
        backdrop-filter: blur(14px);
        border: 1px solid ${input_border} !important;
        color: ${text_primary} !important;
        border-radius: 16px !important;
        box-shadow: inset 0 1px 3px rgba(60,50,120,0.07) !important;
        transition: border-color .25s ease, box-shadow .3s var(--lg-ease) !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: ${accent} !important;
        box-shadow: 0 0 0 4px ${focus_ring}, 0 10px 26px -12px rgba(142,140,245,0.55) !important;
    }
    [data-baseweb="select"] > div {
        background: ${input_bg} !important;
        backdrop-filter: blur(14px);
        border: 1px solid ${input_border} !important;
        border-radius: 14px !important;
        color: ${text_primary} !important;
        transition: border-color .25s ease, box-shadow .3s var(--lg-ease);
    }
    [data-baseweb="select"] > div:hover { border-color: ${btn_hover_border} !important; box-shadow: 0 0 0 3px ${focus_ring}; }
    [data-baseweb="select"] span, [data-baseweb="select"] svg { color: ${text_primary} !important; fill: ${text_primary} !important; }
    [data-baseweb="select"] div, [data-baseweb="select"] input {
        color: ${text_primary} !important;
        -webkit-text-fill-color: ${text_primary} !important;
    }

    /* ---------- Selectbox & Popover Dropdowns (Streamlit 1.50 VirtualDropdown) ---------- */
    html body [data-baseweb="popover"],
    html body [data-testid="stMainMenuPopover"] {
        background: ${popover_bg} !important;
        background-color: ${popover_bg} !important;
        border: 1px solid ${popover_border} !important;
        border-radius: 14px !important;
        box-shadow: 0 18px 44px -14px rgba(15, 12, 40, 0.55) !important;
        overflow: hidden !important;
    }
    html body [data-baseweb="popover"] > div,
    html body [data-baseweb="popover"] > div > div,
    html body [data-baseweb="menu"],
    html body [role="listbox"],
    html body [role="menu"],
    html body [data-testid="stMainMenuList"],
    html body ul[data-testid="stSelectboxVirtualDropdown"],
    html body ul[data-testid="stSelectboxVirtualDropdownEmpty"],
    html body ul[data-testid="stSelectboxVirtualDropdown"] > div,
    html body ul[data-testid="stSelectboxVirtualDropdown"] > div > div {
        background: ${popover_bg} !important;
        background-color: ${popover_bg} !important;
        border: none !important;
        color: ${popover_text} !important;
        -webkit-text-fill-color: ${popover_text} !important;
    }
    html body ul[data-testid="stSelectboxVirtualDropdown"] li,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li[role="option"],
    html body [data-baseweb="popover"] li[role="option"],
    html body [data-testid="stMainMenuPopover"] li[role="option"],
    html body [role="option"] {
        background: ${popover_bg} !important;
        background-color: ${popover_bg} !important;
        color: ${popover_text} !important;
        -webkit-text-fill-color: ${popover_text} !important;
        opacity: 1 !important;
    }
    html body ul[data-testid="stSelectboxVirtualDropdown"] li *,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li div,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li span,
    html body ul[data-testid="stSelectboxVirtualDropdown"] .stTooltipHoverTarget,
    html body ul[data-testid="stSelectboxVirtualDropdown"] .stTooltipHoverTarget div,
    html body [data-baseweb="popover"] li[role="option"] *,
    html body [data-testid="stMainMenuPopover"] *,
    html body [role="option"] * {
        color: ${popover_text} !important;
        -webkit-text-fill-color: ${popover_text} !important;
        opacity: 1 !important;
    }
    html body ul[data-testid="stSelectboxVirtualDropdown"] li:hover,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"],
    html body ul[data-testid="stSelectboxVirtualDropdown"] li[aria-highlighted="true"],
    html body ul[data-testid="stSelectboxVirtualDropdown"] li:focus-visible,
    html body [data-baseweb="popover"] li[role="option"]:hover,
    html body [data-baseweb="popover"] li[role="option"][aria-selected="true"],
    html body [data-testid="stMainMenuPopover"] li[role="option"]:hover,
    html body [role="option"]:hover,
    html body [role="option"][aria-selected="true"],
    html body [role="option"][aria-highlighted="true"] {
        background: ${popover_hover_bg} !important;
        background-color: ${popover_hover_bg} !important;
        color: ${popover_hover_text} !important;
        -webkit-text-fill-color: ${popover_hover_text} !important;
    }
    html body ul[data-testid="stSelectboxVirtualDropdown"] li:hover *,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"] *,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li[aria-highlighted="true"] *,
    html body [data-baseweb="popover"] li[role="option"]:hover *,
    html body [data-testid="stMainMenuPopover"] li[role="option"]:hover *,
    html body [role="option"]:hover *,
    html body [role="option"][aria-selected="true"] * {
        color: ${popover_hover_text} !important;
        -webkit-text-fill-color: ${popover_hover_text} !important;
    }
    html body ul[data-testid="stSelectboxVirtualDropdownEmpty"] li {
        background: ${popover_bg} !important;
        color: ${text_subtle} !important;
        -webkit-text-fill-color: ${text_subtle} !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        --mx: 50%; --my: 50%;
        background: ${input_bg} !important;
        backdrop-filter: blur(16px) saturate(170%);
        border: 1.5px dashed ${dropzone_border} !important;
        border-radius: 20px !important;
        transition: border-color .3s ease, box-shadow .4s var(--lg-ease), transform .4s var(--lg-ease) !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: ${accent} !important;
        box-shadow: 0 0 0 4px ${focus_ring}, 0 16px 34px -16px rgba(142,140,245,0.60);
        transform: translateY(-2px);
    }
    [data-testid="stFileUploaderDropzone"] button {
        border-radius: 12px !important;
        background: ${btn_bg} !important;
        border: 1px solid ${btn_border} !important;
        color: ${text_primary} !important;
        box-shadow: ${btn_shadow} !important;
    }

    /* ---------- Data, alerts, dividers ---------- */
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border-radius: 18px; overflow: hidden;
        border: 1px solid ${card_border};
        box-shadow: ${soft_shadow};
        background: ${card_bg};
    }
    [data-testid="stAlert"] { border-radius: 16px !important; overflow: hidden; box-shadow: ${soft_shadow}; backdrop-filter: blur(14px); }
    hr {
        border: none !important; height: 1px !important;
        background: linear-gradient(90deg, transparent, ${hairline_strong}, transparent) !important;
        margin: 1.6rem 0 !important;
    }
    [data-testid="stCode"] pre, .stCodeBlock pre {
        background: ${code_bg} !important; border-radius: 14px !important;
        border: 1px solid ${card_border} !important;
    }

    /* ---------- Expander (glass) + bulletproof chevron ---------- */
    [data-testid="stExpander"] { background: transparent !important; border: none !important; margin-top: 14px !important; }
    [data-testid="stExpander"] details {
        border: 1px solid ${card_border} !important;
        border-radius: 18px !important;
        background: ${exp_bg} !important;
        backdrop-filter: blur(18px) saturate(170%);
        box-shadow: ${soft_shadow};
        overflow: hidden !important;
    }
    [data-testid="stExpander"] details summary {
        background: ${exp_summary_bg} !important;
        color: ${text_primary} !important;
        padding: 12px 18px !important;
        border-radius: 18px !important;
        transition: background .3s ease !important;
        cursor: pointer !important; user-select: none !important;
        display: flex !important; align-items: center !important;
    }
    [data-testid="stExpander"] details summary:hover { background: ${exp_summary_hover} !important; }
    [data-testid="stExpander"] details summary [data-testid="stIconMaterial"],
    [data-testid="stExpander"] details summary [data-testid="stExpanderToggleIcon"] {
        font-size: 0px !important; color: transparent !important; position: relative !important;
        width: 18px !important; min-width: 18px !important; max-width: 18px !important; height: 18px !important;
        display: inline-flex !important; align-items: center !important; justify-content: center !important;
        margin-right: 10px !important; flex-shrink: 0 !important; overflow: hidden !important; vertical-align: middle !important;
    }
    [data-testid="stExpander"] details summary [data-testid="stIconMaterial"]::after,
    [data-testid="stExpander"] details summary [data-testid="stExpanderToggleIcon"]::after {
        content: "" !important; display: inline-block !important; width: 6.5px !important; height: 6.5px !important;
        border-right: 2.2px solid ${exp_chevron} !important; border-bottom: 2.2px solid ${exp_chevron} !important;
        transform: rotate(-45deg) !important;
        transition: transform .3s var(--lg-ease), border-color .2s ease !important;
        margin-left: -2px !important;
    }
    [data-testid="stExpander"] details[open] summary [data-testid="stIconMaterial"]::after,
    [data-testid="stExpander"] details[open] summary [data-testid="stExpanderToggleIcon"]::after {
        transform: rotate(45deg) !important; border-color: ${exp_chevron_open} !important;
        margin-top: -2px !important; margin-left: 0 !important;
    }

    .sample-pill-title { font-size: 13px; font-weight: 600; color: ${text_subtle}; margin-bottom: 8px; }

    /* ---------- Scrollbar ---------- */
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: ${scroll_thumb}; border-radius: 999px; border: 3px solid transparent; background-clip: content-box; }

    /* Cursor-following light disabled */
    #lg-cursor-glow { display: none !important; }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation: none !important; transition: none !important; }
    }
    ${dark_extra_css}
</style>
""")

DARK_EXTRA_CSS = Template("""
    /* 1. Base text & primary pastel CTA buttons */
    p, label, .stMarkdown, [data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"],
    [data-testid="stToolbar"], [data-testid="stSidebarCollapseButton"] { color: ${text_primary} !important; }
    .stButton button[kind="primary"], .stButton button[kind="primary"] p,
    .stButton button[kind="primary"] span, .stButton button[kind="primary"] div,
    .stDownloadButton button[kind="primary"], .stDownloadButton button[kind="primary"] p,
    .stDownloadButton button[kind="primary"] span, .stDownloadButton button[kind="primary"] div {
        color: #2A2350 !important;
        -webkit-text-fill-color: #2A2350 !important;
    }

    /* 2. Dropdown popovers (st.selectbox VirtualDropdown & header main menu) */
    html body [data-baseweb="popover"],
    html body [data-testid="stMainMenuPopover"] {
        background: #1D183C !important;
        background-color: #1D183C !important;
        color: #F4F2FF !important;
        border: 1px solid rgba(196,181,253,0.34) !important;
        backdrop-filter: blur(20px);
    }
    html body [data-baseweb="popover"] > div,
    html body [data-baseweb="popover"] > div > div,
    html body [data-baseweb="menu"],
    html body [role="listbox"],
    html body [role="menu"],
    html body [data-testid="stMainMenuList"],
    html body ul[data-testid="stSelectboxVirtualDropdown"],
    html body ul[data-testid="stSelectboxVirtualDropdownEmpty"],
    html body ul[data-testid="stSelectboxVirtualDropdown"] > div,
    html body ul[data-testid="stSelectboxVirtualDropdown"] > div > div {
        background: #1D183C !important;
        background-color: #1D183C !important;
        color: #F4F2FF !important;
        -webkit-text-fill-color: #F4F2FF !important;
    }
    html body ul[data-testid="stSelectboxVirtualDropdown"] li,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li[role="option"],
    html body [data-baseweb="popover"] li[role="option"],
    html body [data-testid="stMainMenuPopover"] li[role="option"],
    html body [role="option"] {
        background: #1D183C !important;
        background-color: #1D183C !important;
        color: #F4F2FF !important;
        -webkit-text-fill-color: #F4F2FF !important;
        opacity: 1 !important;
    }
    html body ul[data-testid="stSelectboxVirtualDropdown"] li *,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li div,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li span,
    html body ul[data-testid="stSelectboxVirtualDropdown"] .stTooltipHoverTarget,
    html body ul[data-testid="stSelectboxVirtualDropdown"] .stTooltipHoverTarget div,
    html body [data-baseweb="popover"] *,
    html body [data-baseweb="menu"] *,
    html body [role="listbox"] *,
    html body [role="menu"] *,
    html body [role="option"] *,
    html body [data-testid="stMainMenuPopover"] * {
        color: #F4F2FF !important;
        -webkit-text-fill-color: #F4F2FF !important;
        opacity: 1 !important;
    }
    html body ul[data-testid="stSelectboxVirtualDropdown"] li:hover,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"],
    html body ul[data-testid="stSelectboxVirtualDropdown"] li[aria-highlighted="true"],
    html body ul[data-testid="stSelectboxVirtualDropdown"] li:focus-visible,
    html body [data-baseweb="popover"] li[role="option"]:hover,
    html body [data-baseweb="popover"] li[role="option"][aria-selected="true"],
    html body [data-testid="stMainMenuPopover"] li[role="option"]:hover,
    html body [role="option"]:hover,
    html body [role="option"][aria-selected="true"],
    html body [role="option"][aria-highlighted="true"] {
        background: #362E6B !important;
        background-color: #362E6B !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    html body ul[data-testid="stSelectboxVirtualDropdown"] li:hover *,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"] *,
    html body ul[data-testid="stSelectboxVirtualDropdown"] li[aria-highlighted="true"] *,
    html body [data-baseweb="popover"] li[role="option"]:hover *,
    html body [data-testid="stMainMenuPopover"] li[role="option"]:hover *,
    html body [role="option"]:hover *,
    html body [role="option"][aria-selected="true"] * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    [data-baseweb="select"] input {
        color: #F4F2FF !important;
        -webkit-text-fill-color: #F4F2FF !important;
        caret-color: #C4B5FD !important;
    }
    [data-baseweb="select"] input::placeholder {
        color: rgba(211, 207, 238, 0.65) !important;
        -webkit-text-fill-color: rgba(211, 207, 238, 0.65) !important;
        opacity: 1 !important;
    }

    /* 3. Text input & textarea placeholders + caret */
    .stTextInput input::placeholder, .stTextArea textarea::placeholder {
        color: rgba(211, 207, 238, 0.65) !important;
        -webkit-text-fill-color: rgba(211, 207, 238, 0.65) !important;
        opacity: 1 !important;
    }
    .stTextInput input, .stTextArea textarea {
        color: #F4F2FF !important;
        -webkit-text-fill-color: #F4F2FF !important;
        caret-color: #C4B5FD !important;
    }
    [data-baseweb="input"] svg, [data-baseweb="base-input"] svg { fill: #D3CFEE !important; color: #D3CFEE !important; }

    /* 4. Tooltips & help '?' icons */
    [data-baseweb="tooltip"], [data-baseweb="tooltip"] > div, [data-testid="stTooltipContent"], [role="tooltip"] {
        background: rgba(24,20,48,0.96) !important;
        color: #F4F2FF !important;
        -webkit-text-fill-color: #F4F2FF !important;
        border: 1px solid rgba(196,181,253,0.32) !important;
        border-radius: 10px !important;
        backdrop-filter: blur(14px);
    }
    [data-baseweb="tooltip"] *, [data-testid="stTooltipContent"] *, [role="tooltip"] * {
        color: #F4F2FF !important;
        -webkit-text-fill-color: #F4F2FF !important;
    }
    [data-testid="stTooltipIcon"] svg { stroke: #C4B5FD !important; color: #C4B5FD !important; }

    /* 5. File Uploader dropzone & uploaded file list */
    [data-testid="stFileUploaderDropzone"] { color: #F4F2FF !important; }
    [data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span { color: #BDB8DE !important; }
    [data-testid="stFileUploaderDropzone"] svg { fill: #C4B5FD !important; color: #C4B5FD !important; }
    [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] * { color: #F4F2FF !important; }
    [data-testid="stFileUploaderFile"] small { color: #A09CC4 !important; }
    [data-testid="stFileUploaderFile"] svg, [data-testid="stFileUploaderDeleteBtn"] svg {
        fill: #D3CFEE !important; color: #D3CFEE !important;
    }

    /* 6. Sliders */
    [data-testid="stSlider"] [data-testid="stThumbValue"] { color: #C4B5FD !important; }
    [data-testid="stSlider"] [data-testid="stTickBarMin"],
    [data-testid="stSlider"] [data-testid="stTickBarMax"] { color: #BDB8DE !important; }

    /* 7. Radio, Checkbox & Toggle labels */
    [data-testid="stRadio"] label, [data-testid="stRadio"] p,
    [data-testid="stCheckbox"] label, [data-testid="stCheckbox"] p,
    [data-testid="stToggle"] label, [data-testid="stToggle"] p { color: #F4F2FF !important; }

    /* 8. Inline code, Code blocks & Copy button */
    :not(pre) > code {
        background: rgba(142,140,245,0.22) !important;
        color: #E9E6FF !important;
        border: 1px solid rgba(196,181,253,0.28) !important;
        padding: 1px 6px !important;
        border-radius: 6px !important;
    }
    [data-testid="stCode"] pre, .stCodeBlock pre, [data-testid="stCode"] code { color: #E9E6FF !important; }
    [data-testid="stCode"] button svg { fill: #D3CFEE !important; color: #D3CFEE !important; }

    /* 9. Alerts, Toasts, Spinners, Header & Expander summary label */
    [data-testid="stAlert"] {
        background: rgba(44,38,80,0.55) !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        color: #F4F2FF !important;
    }
    [data-testid="stAlert"] p, [data-testid="stAlert"] div { color: #F4F2FF !important; }
    [data-testid="stToast"] {
        background: rgba(29,24,60,0.95) !important;
        border: 1px solid rgba(196,181,253,0.32) !important;
        color: #F4F2FF !important;
    }
    [data-testid="stToast"] * { color: #F4F2FF !important; }
    [data-testid="stSpinner"] * { color: #F4F2FF !important; }
    [data-testid="stHeader"] button, [data-testid="stHeader"] span, [data-testid="stHeader"] svg,
    [data-testid="collapsedControl"] svg { color: #F4F2FF !important; fill: #F4F2FF !important; }
    [data-testid="stExpander"] details summary p { color: #F4F2FF !important; }

    /* 10. Modals, Dialogs & Element Hover Toolbars */
    [data-baseweb="modal"], [role="dialog"], [role="dialog"] > div {
        background: #1D183C !important;
        color: #F4F2FF !important;
        border: 1px solid rgba(196,181,253,0.34) !important;
    }
    [data-baseweb="modal"] *, [role="dialog"] * { color: #F4F2FF !important; }
    [data-testid="stElementToolbar"] {
        background: rgba(29,24,60,0.94) !important;
        border: 1px solid rgba(196,181,253,0.28) !important;
    }
    [data-testid="stElementToolbarButton"], [data-testid="stElementToolbarButton"] svg {
        color: #F4F2FF !important;
        fill: #F4F2FF !important;
    }
""")

T["dark_extra_css"] = DARK_EXTRA_CSS.substitute(T) if is_dark else ""
st.markdown(LIQUID_GLASS_CSS.substitute(T), unsafe_allow_html=True)

# ---------------------------------------------------------
# Load Cached Resources
# ---------------------------------------------------------
@st.cache_resource
def get_model():
    return load_trained_model()

@st.cache_data
def get_overview():
    return get_dataset_overview()

model = get_model()
dataset_info = get_overview()

# ---------------------------------------------------------
# Active Model Metadata & Top Bar (Dark / Light Mode) + Full-Screen Hero
# ---------------------------------------------------------
current_metrics = load_metrics() or {}
active_model_label = current_metrics.get("model_name", "TF-IDF + Logistic Regression")
active_acc = current_metrics.get("accuracy")
total_corpus = dataset_info.get("total_samples", 0) or 26162
active_acc_txt = f"{active_acc:.1%}" if isinstance(active_acc, (int, float)) else "-"

top_spacer, top_toggle_col = st.columns([6.2, 1.3])
with top_toggle_col:
    st.toggle(
        "🌙 Dark Mode",
        key="dark_mode",
        help="เปิด/ปิดโหมดมืด (Light Mode / Dark Mode)"
    )

st.markdown(f"""
<div class="hero-container">
    <span class="hero-orb o1"></span><span class="hero-orb o2"></span><span class="hero-orb o3"></span>
    <div class="mac-chrome">
        <span class="mac-dot r"></span><span class="mac-dot y"></span><span class="mac-dot g"></span>
        <span class="mac-title">Thai Sentiment Studio • ระบบวิเคราะห์คอมเม้นลูกค้า AI</span>
    </div>
    <div class="hero-top-grid">
        <div>
            <div class="hero-brand-row">
                <div class="hero-logo-box">⚡</div>
                <div>
                    <div class="hero-badge" style="margin-bottom: 4px;"><span class="dot"></span> AI Sentiment &amp; CRM Analytics</div>
                    <div class="hero-title" style="margin-bottom: 0;">Thai Sentiment Studio</div>
                </div>
            </div>
            <div class="hero-status-pill">
                <span class="lg-pulse" style="height: 8px; width: 8px; background-color: #4CC9A0; border-radius: 50%; display: inline-block; box-shadow: 0 0 8px #4CC9A0;"></span>
                <b>พร้อมใช้งาน</b> • โมเดล: <b>{active_model_label}</b> ({active_acc_txt}) • คลังข้อมูลฝึก AI {total_corpus:,} รีวิว
            </div>
            <div class="hero-chips" style="margin-top: 6px;">
                <span class="hero-chip">⚡ วิเคราะห์ไฟล์ด่วน</span>
                <span class="hero-chip">📊 สรุป Dashboard</span>
                <span class="hero-chip">🧠 เทรน AI หลังบ้าน</span>
            </div>
        </div>
        <div class="hero-howto-card">
            <div class="hero-howto-title">📖 How to Use </div>
            <div class="hero-howto-list">
                <div><b>1. อัปโหลดไฟล์</b> — นำเข้า .csv / .xlsx / .txt (หรือกดลองชุดตัวอย่าง 240 ข้อความ)</div>
                <div><b>2. กดวิเคราะห์</b> — AI แยก <b>ดี / ก่ำกึ่ง / ทั่วไป / ไม่ดี</b> และจุดชม–ติให้อัตโนมัติ</div>
                <div><b>3. ดูสรุป</b> — เช็กกราฟ แพลตฟอร์ม เคสด่วน บน Dashboard &amp; โหลดรายงาน</div>
            </div>
            <div class="hero-howto-foot">
                <b>เมนูหลัก:</b> วิเคราะห์ไฟล์ / ทดสอบเดี่ยว &nbsp;•&nbsp; <b>เมนูรอง:</b> เทรนโมเดล / คลังข้อมูลอ้างอิง
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Shared Helpers (File Parsing & Label Normalization)
# ---------------------------------------------------------
def _normalize_sentiment_label(val) -> str:
    s = str(val).strip().lower()
    if s in {"pos", "positive", "1", "เชิงบวก", "บวก", "ดี"}:
        return "เชิงบวก"
    if s in {"neg", "negative", "-1", "2", "เชิงลบ", "ลบ", "ไม่ดี"}:
        return "เชิงลบ"
    if s in {"neu", "neutral", "0", "เชิงกลาง", "กลาง", "ทั่วไป"}:
        return "เชิงกลาง"
    return str(val).strip()


def _read_uploaded_comment_files(uploaded_files) -> pd.DataFrame:
    """Reads one or multiple CSV / Excel (.xlsx) / TXT comment files into one DataFrame."""
    frames = []
    for f in uploaded_files:
        fname = f.name
        ext = os.path.splitext(fname)[1].lower()
        df_part = None
        if ext == ".csv":
            for enc in ("utf-8-sig", "utf-8", "cp874", "tis-620"):
                try:
                    f.seek(0)
                    df_part = pd.read_csv(f, encoding=enc)
                    break
                except Exception:
                    continue
        elif ext in (".xlsx", ".xls"):
            f.seek(0)
            df_part = pd.read_excel(f, engine="openpyxl")
        elif ext == ".txt":
            f.seek(0)
            raw_bytes = f.read()
            decoded = None
            for enc in ("utf-8-sig", "utf-8", "cp874", "tis-620"):
                try:
                    decoded = raw_bytes.decode(enc)
                    break
                except Exception:
                    continue
            if decoded is not None:
                lines = [ln.strip() for ln in decoded.splitlines() if ln.strip()]
                df_part = pd.DataFrame({"comment_text": lines})

        if df_part is not None and not df_part.empty:
            df_part = df_part.copy()
            if len(uploaded_files) > 1:
                df_part["Source_File"] = fname
            frames.append(df_part)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _detect_comment_column(columns) -> int:
    """Returns best index for comment text column."""
    preferred = ["review_text", "comment_text", "comment", "review", "text", "message", "ข้อความ", "รีวิว", "คอมเม้น"]
    cols_lower = [str(c).lower() for c in columns]
    for p in preferred:
        for i, c in enumerate(cols_lower):
            if p in c:
                return i
    return 0


def _detect_label_column(columns, exclude_col=None) -> int:
    """Returns best index for sentiment label column."""
    preferred = ["sentiment_th", "sentiment", "label", "class", "ความรู้สึก", "ผล", "หมวดหมู่", "คำตอบ"]
    cols_lower = [str(c).lower() for c in columns]
    for p in preferred:
        for i, c in enumerate(cols_lower):
            if columns[i] != exclude_col and p in c:
                return i
    for i, c in enumerate(columns):
        if c != exclude_col:
            return i
    return 0


def _detect_platform_column(columns):
    """Returns column name representing platform/channel if present, else None."""
    preferred = ["ช่องทาง", "platform", "channel", "source_channel", "แหล่งที่มา"]
    for p in preferred:
        for c in columns:
            if p == str(c).strip().lower():
                return c
    for p in preferred:
        for c in columns:
            if p in str(c).strip().lower():
                return c
    return None


# ---------------------------------------------------------
# Product Tabs (Batch File Analysis & Dashboard as Default!)
# ---------------------------------------------------------
tab_batch, tab_live, tab_train, tab_explore = st.tabs([
    "📊 วิเคราะห์ไฟล์ & Dashboard",
    "✍️ ทดสอบคอมเม้นเดี่ยว",
    "🧠 เทรนโมเดล (ผู้ดูแล)",
    "🔍 คลังข้อมูลอ้างอิง"
])

# =========================================================
# TAB 1: Live Inference (Single Review)
# =========================================================
with tab_live:
    col_input, col_result = st.columns([1.15, 1], gap="large")
    
    with col_input:
        st.markdown(f"""
        <div class="lg-sec" style="margin-top: 4px;">
            <div class="lg-sec-head">
                <span class="lg-tag">INPUT</span>
                <span class="lg-sec-title">ใส่ข้อความคอมเม้น</span>
            </div>
            <div class="lg-sec-sub">พิมพ์ข้อความรีวิวหรือกดเลือกตัวอย่างด้านล่าง เพื่อดูผลทันที</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Manage review text in session state so sample buttons update instantly
        if "review_input" not in st.session_state:
            st.session_state["review_input"] = "ส่งของไวมากครับ สินค้าคุณภาพดีตรงปก แพ็คมาแน่นหนา แอดมินตอบแชทสุภาพมาก ประทับใจร้านนี้"

        def set_sample_review(text: str):
            st.session_state["review_input"] = text

        st.markdown("<div class='sample-pill-title'>⚡ กดลองข้อความตัวอย่าง:</div>", unsafe_allow_html=True)
        pill_col1, pill_col2, pill_col3, pill_col4 = st.columns(4)
        
        pill_col1.button(
            "🟢 ดี", 
            use_container_width=True,
            on_click=set_sample_review,
            args=("ของจึ้งมากแม่ ตรงปกไม่จกตา แพ็คของดีเว่อร์ เต็มสิบไม่หักเลยจ้า",)
        )
        pill_col2.button(
            "🟣 ก่ำกึ่ง", 
            use_container_width=True,
            on_click=set_sample_review,
            args=("ร้านแพคของดีมาก ของจึ้งตรงปกสุดๆ แต่ขนส่งส่งช้าเกิ๊น รอนานจนนอย",)
        )
        pill_col3.button(
            "🟡 ทั่วไป", 
            use_container_width=True,
            on_click=set_sample_review,
            args=("ได้รับพัสดุเรียบร้อยแล้วครับ สินค้าครบถ้วนตามสั่ง ยังไม่ได้ลองเปิดใช้งาน",)
        )
        pill_col4.button(
            "🔴 ไม่ดี", 
            use_container_width=True,
            on_click=set_sample_review,
            args=("งานบ้งมาก จกตาไม่ตรงปก แอดมินดองแชทข้ามวัน ช็อตฟีลสุดๆ",)
        )

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        user_text = st.text_area(
            "Review Input",
            key="review_input",
            height=135,
            placeholder="พิมพ์หรือวางข้อความรีวิวของลูกค้าที่นี่...",
            label_visibility="collapsed"
        )

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        analyze_clicked = st.button("🚀 วิเคราะห์ข้อความ", type="primary", use_container_width=True)

    with col_result:
        st.markdown(f"""
        <div class="lg-sec" style="margin-top: 4px;">
            <div class="lg-sec-head">
                <span class="lg-tag">RESULT</span>
                <span class="lg-sec-title">ผลการวิเคราะห์</span>
            </div>
            <div class="lg-sec-sub">สรุปความรู้สึก (ดี/ไม่ดี) ประเด็นปัญหา และคำแนะนำสำหรับทีมดูแลลูกค้า</div>
        </div>
        """, unsafe_allow_html=True)
        
        if user_text.strip() and model is not None:
            pred_data = analyze_comment(model, user_text)
            sentiment = pred_data["prediction"]
            confidence = pred_data["confidence"]
            probabilities = pred_data["probabilities"]
            
            issue_category, matched_kws = classify_crm_issue(
                user_text, negative_clauses=pred_data.get("negative_parts")
            )
            crm_meta = determine_crm_priority(sentiment, issue_category)
            
            # Sentiment Card
            if sentiment == "เชิงบวก":
                card_cls = "pos"
                title_icon = "🟢 เชิงบวก (Positive Sentiment)"
            elif sentiment == "ก่ำกึ่ง (ผสม)":
                card_cls = "mix"
                title_icon = "🟣 ก่ำกึ่ง / ผสม (Mixed Sentiment)"
            elif sentiment == "เชิงลบ":
                card_cls = "neg"
                title_icon = "🔴 เชิงลบ (Negative Sentiment)"
            else:
                card_cls = "neu"
                title_icon = "🟡 เชิงกลาง (Neutral Sentiment)"
                
            st.markdown(f"""
            <div class="sentiment-card {card_cls}">
                <div class="sentiment-title {card_cls}">{title_icon}</div>
                <div style='font-size: 14.5px; color: {T["text_secondary"]}; margin-top: 4px;'>
                    ระดับความมั่นใจของโมเดล: <strong style='font-size: 22px; color: {T["text_primary"]};'>{confidence:.1%}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if pred_data.get("is_mixed") and (pred_data.get("positive_parts") or pred_data.get("negative_parts")):
                pos_txt = " / ".join(pred_data["positive_parts"]) if pred_data["positive_parts"] else "-"
                neg_txt = " / ".join(pred_data["negative_parts"]) if pred_data["negative_parts"] else "-"
                st.markdown(f"""
                <div class="lg-summary-grid" style="margin: 0 0 14px 0;">
                    <div class="lg-mini-box" style="border-left: 3px solid #4CC9A0;">
                        <div class="lg-mini-lbl">🟢 จุดที่ลูกค้าชม</div>
                        <div class="lg-mini-val" style="font-size: 14px;">{pos_txt}</div>
                    </div>
                    <div class="lg-mini-box" style="border-left: 3px solid #F07A8E;">
                        <div class="lg-mini-lbl">🔴 จุดที่ลูกค้าติ</div>
                        <div class="lg-mini-val" style="font-size: 14px;">{neg_txt}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # Probability Distribution Chart
            df_prob = pd.DataFrame(list(probabilities.items()), columns=["Sentiment", "Probability"])
            fig_prob = px.bar(
                df_prob,
                x="Probability",
                y="Sentiment",
                orientation="h",
                text=df_prob["Probability"].apply(lambda x: f"{x:.1%}"),
                color="Sentiment",
                color_discrete_map={"เชิงบวก": "#4CC9A0", "เชิงกลาง": "#F2B65A", "เชิงลบ": "#F07A8E"}
            )
            fig_prob.update_layout(
                xaxis=dict(range=[0, 1], showgrid=True, gridcolor=T["chart_grid"], tickformat=".0%", tickfont=dict(color=T["chart_tick"])),
                yaxis=dict(title="", tickfont=dict(color=T["text_primary"])),
                height=150,
                margin=dict(t=5, b=5, l=10, r=10),
                showlegend=False,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color=T["text_primary"], family=T["plotly_font"]),
            )
            st.plotly_chart(fig_prob, use_container_width=True)
            
            # CRM Action Box
            st.markdown(f"""
            <div class="crm-box">
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <span style='font-size: 13px; font-weight: 600; color: {T["text_muted"]};'>CRM ISSUE TAG</span>
                    <span class='crm-badge' style='background: {crm_meta["color"]}22; color: {crm_meta["color"]}; border: 1px solid {crm_meta["color"]}55;'>
                        {crm_meta["level"]}
                    </span>
                </div>
                <div style='font-size: 16.5px; font-weight: 700; color: {T["text_primary"]}; margin: 6px 0;'>
                    {issue_category}
                </div>
                <div style='font-size: 13.5px; color: {T["text_secondary"]};'>
                    <strong>การดำเนินการ:</strong> {crm_meta["action"]}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("🛠️ ดูขั้นตอนการตัดคำ (เบื้องหลังระบบ)"):
                prep = preprocess_for_display(user_text)
                s_pos_disp = ", ".join(pred_data.get("slang_pos") or []) or "ไม่มี"
                s_neg_disp = ", ".join(pred_data.get("slang_neg") or []) or "ไม่มี"
                st.markdown(f"**คำสำคัญที่ตรวจพบ:** `{', '.join(matched_kws) if matched_kws else 'ไม่มี'}`")
                st.markdown(f"**คำศัพท์ยุคใหม่ / สแลงที่จับได้:** 🟢 `{s_pos_disp}` | 🔴 `{s_neg_disp}`")
                st.markdown(f"**ข้อความหลังทำความสะอาด:**")
                st.code(prep["cleaned_text"], language="text")
                st.markdown(f"**ผลตัดคำ (`PyThaiNLP`) — {prep['token_count']} คำ:**")
                st.code(prep["tokenized_display"], language="text")
        else:
            st.info("กรุณากรอกข้อความเพื่อเริ่มการวิเคราะห์")

# =========================================================
# TAB 1 (DEFAULT): Bulk Comment File Analyzer & Executive Dashboard
# =========================================================
with tab_batch:
    st.markdown(f"""
    <div class="lg-sec" style="margin-top: 2px;">
        <div class="lg-sec-head">
            <span class="lg-tag">STEP 1</span>
            <span class="lg-sec-title">นำเข้าไฟล์คอมเม้น</span>
        </div>
        <div class="lg-sec-sub">รองรับ .csv, .xlsx, .txt — เลือกหลายไฟล์พร้อมกันได้</div>
    </div>
    """, unsafe_allow_html=True)

    # Ready-to-download template CSV (25 diverse modern E-Commerce & Gen Z comments)
    sample_template_df = pd.DataFrame({
        "ช่องทาง": [
            "Shopee", "TikTok Shop", "LINE OA", "Lazada", "Facebook Live", "Shopee",
            "TikTok Shop", "Shopee", "Lazada", "Facebook Live", "Shopee", "TikTok Shop",
            "Shopee", "TikTok Shop", "Lazada", "Shopee", "Lazada", "LINE OA",
            "Shopee", "TikTok Shop", "Lazada", "LINE OA", "Shopee", "Shopee",
            "Shopee",
        ],
        "หมวดสินค้า": [
            "ความงามและสกินแคร์", "อิเล็กทรอนิกส์และแกดเจ็ต", "แฟชั่นและเครื่องแต่งกาย", "แฟชั่นและเครื่องแต่งกาย",
            "ของใช้ในบ้านและเฟอร์นิเจอร์", "อาหารและเครื่องดื่ม",
            "แฟชั่นและเครื่องแต่งกาย", "อิเล็กทรอนิกส์และแกดเจ็ต", "ของใช้ในบ้านและเฟอร์นิเจอร์",
            "แฟชั่นและเครื่องแต่งกาย", "อิเล็กทรอนิกส์และแกดเจ็ต", "ความงามและสกินแคร์",
            "ของใช้ในบ้านและเฟอร์นิเจอร์", "ความงามและสกินแคร์", "อิเล็กทรอนิกส์และแกดเจ็ต",
            "อาหารและเครื่องดื่ม", "อิเล็กทรอนิกส์และแกดเจ็ต", "แฟชั่นและเครื่องแต่งกาย",
            "อิเล็กทรอนิกส์และแกดเจ็ต", "ความงามและสกินแคร์", "ของใช้ในบ้านและเฟอร์นิเจอร์",
            "อิเล็กทรอนิกส์และแกดเจ็ต", "อาหารและเครื่องดื่ม", "แม่และเด็ก / สัตว์เลี้ยง",
            "แฟชั่นและเครื่องแต่งกาย",
        ],
        "ข้อความรีวิว": [
            "ของจึ้งมากแม่ ตรงปกไม่จกตา แพ็คของดีเว่อร์ เต็มสิบไม่หักเลยจ้า",
            "ส่งไวแบบติดจรวด สั่งเมื่อวานวันนี้ได้แล้ว ของแทร่แน่นอนร้านนี้",
            "อวยยศให้ร้านนี้เลย แอดมินตอบแชทไวมาก ใส่ใจลูกค้าสุดๆ ประทับใจ",
            "งานต๊าชมาก สีสวยละมุนตรงปก คุ้มเกิ๊นเมื่อเทียบกับราคาที่จ่าย",
            "ร้านนี้ตัวมัมเรื่องแพ็คของ ห่อบับเบิ้ลมาหนาแน่น ของถึงมือปลอดภัยครบถ้วน",
            "รสชาติอร่อยฉ่ำมาก ไม่หวานเลี่ยน แพ็คแช่เย็นมาอย่างดี ส่งไวมากครับ",
            "งานบ้งมาก จกตาสุดๆ ไม่ตรงปกเลยสักนิด ผิดหวังมาก เสียดายเงิน",
            "แอดมินดองแชทข้ามวัน ทักไปถามเรื่องของไม่ครบก็อ่านไม่ตอบ ช็อตฟีลเกิ๊น",
            "ส่งช้าเกิ๊น รอจนลืมว่าสั่งไป แถมขนส่งโยนของจนกล่องบุบยับเยินหมดแล้ว",
            "ร้านแกงกันแรงมาก สั่งสีครีมแต่ส่งสีดำมาให้ แถมทักไปขอเปลี่ยนก็เมินแชท",
            "เปิดกล่องมาคือพังตุยคามือเลย ใช้งานไม่ได้ตั้งแต่ครั้งแรก ห่วยมาก",
            "ของหมดอายุอีกสองเดือนข้างหน้า ทำไมเอามาเซลล์แบบนี้ ไม่ซื่อสัตย์เลย",
            "ร้านแพคของดีแต่ขนส่งส่งช้า",
            "ของจึ้งมากตรงปกสุดๆ แต่แอดมินดองแชทช็อตฟีลเกิ๊น",
            "ส่งไวเว่อร์ แต่ของข้างในพังตุยใช้งานไม่ได้ตั้งแต่แกะกล่อง",
            "สินค้าคุณภาพดีเกินต้าน เสียดายขนส่งทำกล่องบุบยับไปหน่อย",
            "ราคาแอบแรงไปนิด แต่คุณภาพดีคุ้มค่ามาก ใช้แล้วไม่ผิดหวัง",
            "แอดมินตอบแชทไวสุภาพมาก แต่สินค้าสีเพี้ยนไม่ค่อยตรงปกเท่าไหร่",
            "ได้รับพัสดุเรียบร้อยแล้วครับ สินค้าครบถ้วนตามสั่ง ยังไม่ได้ลองเปิดใช้งาน",
            "ของถึงมือแล้วค่ะ เดี๋ยวลองใช้ดูก่อนแล้วจะกลับมารีวิวเพิ่มเติมให้นะคะ",
            "อยากรู้ว่ามีบริการออกใบกำกับภาษีแบบ e-Tax ส่งทางอีเมลไหมคะ",
            "สอบถามหน่อยครับ รุ่นนี้ใช้กับหัวชาร์จ 65W ของยี่ห้ออื่นได้ไหม",
            "จัดส่งตามเวลาปกติ ไม่ช้าไม่เร็ว ประมาณ 3 วันได้รับของค่ะ",
            "สินค้ามาถึงสภาพปกติ ไม่มีอะไรเสียหายหรือขาดตกครับ",
            "พ่อค้าให้คำแนะนำดีแต่ขนส่งตุ่ยดุ๋ยจัด",
        ],
    })
    template_csv_bytes = sample_template_df.to_csv(index=False).encode("utf-8-sig")

    col_u1, col_u2 = st.columns([1.65, 1], gap="medium")
    with col_u1:
        uploaded_files = st.file_uploader(
            "ลากไฟล์มาวางหรือเลือกไฟล์",
            type=["csv", "xlsx", "txt"],
            accept_multiple_files=True,
            key="batch_multi_uploader",
        )
    with col_u2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        load_sample = st.button(
            "📥 ดาวน์โหลดลองชุดตัวอย่าง",
            use_container_width=True,
            help="ยังไม่มีไฟล์? กดปุ่มนี้เพื่อโหลดคอมเม้นลูกค้า ",
        )
        st.download_button(
            "📄 โหลดฟอร์มตัวอย่าง (.csv)",
            data=template_csv_bytes,
            file_name="sample_comments_template.csv",
            mime="text/csv",
            use_container_width=True,
            help="โหลดไปดูรูปแบบหรือใส่คอมเม้นของร้านคุณแล้วอัปโหลดกลับเข้ามา",
        )

    uploaded_sig = tuple((f.name, f.size) for f in uploaded_files) if uploaded_files else None
    if load_sample:
        st.session_state["batch_input_df"] = load_sample_data()
        st.session_state["batch_input_source"] = "ชุดตัวอย่าง 240 ข้อความ (Demo)"
        st.toast("โหลดชุดตัวอย่าง 240 ข้อความแล้ว กดปุ่มเริ่มวิเคราะห์ด้านล่างได้เลย", icon="✅")
    elif uploaded_files and uploaded_sig != st.session_state.get("batch_last_upload_sig"):
        try:
            df_loaded = _read_uploaded_comment_files(uploaded_files)
            if df_loaded.empty:
                st.warning("⚠️ ไม่พบข้อความในไฟล์ที่อัปโหลด กรุณาตรวจสอบว่าไฟล์มีข้อมูลและบันทึกเป็น UTF-8 หรือ Excel (.xlsx)")
            else:
                st.session_state["batch_input_df"] = df_loaded
                st.session_state["batch_input_source"] = ", ".join([f.name for f in uploaded_files])
                st.session_state["batch_last_upload_sig"] = uploaded_sig
        except Exception as exc:
            st.error(f"❌ ไม่สามารถอ่านไฟล์ที่อัปโหลดได้ ({exc}) กรุณาตรวจสอบว่าเป็นไฟล์ CSV, Excel (.xlsx) หรือ TXT ที่ถูกต้อง")

    df_batch_in = st.session_state.get("batch_input_df")

    if df_batch_in is not None and not df_batch_in.empty:
        src_name = st.session_state.get("batch_input_source", "ไฟล์ที่อัปโหลด")
        st.markdown(f"""
        <div class="lg-sec">
            <div class="lg-sec-head">
                <span class="lg-tag">STEP 2</span>
                <span class="lg-sec-title">เริ่มวิเคราะห์</span>
                <span class="lg-tag sec">พร้อมวิเคราะห์: {src_name} • {len(df_batch_in):,} ข้อความ</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("👀 ดูตัวอย่างข้อมูลในไฟล์ (5 แถวแรก)"):
            st.dataframe(df_batch_in.head(5), use_container_width=True)

        default_col_idx = _detect_comment_column(df_batch_in.columns)
        target_col = st.selectbox(
            "เลือกคอลัมน์ข้อความ:",
            df_batch_in.columns,
            index=default_col_idx,
            key="batch_target_col",
            help="เลือกชื่อคอลัมน์ที่เก็บข้อความรีวิวหรือคอมเม้นของลูกค้า",
        )

        retrain_before_run = False
        retrain_model_type = SUPPORTED_MODEL_TYPES[0]
        optional_label_col = "(ไม่มี — ใช้ชุดข้อมูลหลักของระบบเทรน)"
        with st.expander("⚙️ ตัวเลือกเพิ่มเติม: เทรนโมเดล AI ใหม่ก่อนวิเคราะห์ (สำหรับผู้ดูแล)"):
            retrain_before_run = st.checkbox(
                "🧠 สั่งเทรนโมเดล AI ใหม่ก่อนวิเคราะห์",
                value=False,
                help="ผู้ใช้ทั่วไปไม่จำเป็นต้องติ๊ก (ระบบใช้โมเดลหลักที่พร้อมอยู่แล้ว) — ติ๊กเฉพาะเมื่อไฟล์นี้มีคอลัมน์เฉลยหรืออยากเปลี่ยนสมองกล AI",
            )
            if retrain_before_run:
                rt_c1, rt_c2 = st.columns(2)
                with rt_c1:
                    retrain_model_type = st.selectbox(
                        "รูปแบบสมองกล AI:",
                        SUPPORTED_MODEL_TYPES,
                        index=0,
                        key="batch_retrain_algo",
                        help="Logistic Regression: สมดุลและแม่นยำ (แนะนำ) | LinearSVC: ข้อความหลากหลาย | Naive Bayes: เร็วที่สุด | Random Forest: โหวตหลายต้นไม้",
                    )
                with rt_c2:
                    label_choices = ["(ไม่มี — ใช้ชุดข้อมูลหลักของระบบเทรน)"] + [
                        c for c in df_batch_in.columns if c != target_col
                    ]
                    optional_label_col = st.selectbox(
                        "คอลัมน์เฉลย ดี/ไม่ดี ในไฟล์นี้ (ถ้ามี):",
                        label_choices,
                        index=0,
                        key="batch_retrain_label_col",
                        help="หากไฟล์มีคอลัมน์ระบุว่า ดี/ไม่ดี/ทั่วไป สามารถเลือกเพื่อสอนเพิ่มก่อนวิเคราะห์ได้",
                    )

        run_btn = st.button(
            "🚀 เริ่มวิเคราะห์ & สรุป Dashboard",
            type="primary",
            use_container_width=True,
        )

        if run_btn:
            t_all = time.time()
            active_model = model
            retrain_info = None

            if retrain_before_run:
                with st.spinner("🧠 ขั้นตอนที่ 1/2: กำลังเทรนและอัปเดตโมเดล AI หลังบ้าน..."):
                    df_tr_base = load_train_data()
                    df_te_base = load_test_data()
                    if optional_label_col != "(ไม่มี — ใช้ชุดข้อมูลหลักของระบบเทรน)":
                        extra_df = pd.DataFrame({
                            "review_text": df_batch_in[target_col].astype(str),
                            "sentiment_th": df_batch_in[optional_label_col].apply(_normalize_sentiment_label),
                        })
                        extra_df = extra_df[extra_df["sentiment_th"].isin({"เชิงบวก", "เชิงกลาง", "เชิงลบ"})]
                        if not extra_df.empty:
                            df_tr_base = pd.concat([df_tr_base, extra_df], ignore_index=True)

                    active_model, retrain_info = train_and_evaluate(
                        df_tr_base,
                        df_te_base,
                        save_artifacts=True,
                        model_type=retrain_model_type,
                    )
                    get_model.clear()
                    get_overview.clear()

            with st.spinner("⚡ กำลังวิเคราะห์คอมเม้นทั้งหมดและจัดทำ Dashboard..."):
                df_res = df_batch_in.copy()
                raw_texts = df_res[target_col].fillna("").astype(str).tolist()

                batch_results = analyze_batch(active_model, raw_texts)

                good_bad_map = {
                    "เชิงบวก": "🟢 ดี (Positive)",
                    "ก่ำกึ่ง (ผสม)": "🟣 ก่ำกึ่ง (Mixed)",
                    "เชิงกลาง": "🟡 ทั่วไป (Neutral)",
                    "เชิงลบ": "🔴 ไม่ดี (Negative)",
                }
                sents, confs, issues, prios, pos_parts_col, neg_parts_col = [], [], [], [], [], []
                for txt, item in zip(raw_texts, batch_results):
                    sent = item["prediction"]
                    conf = item["confidence"]
                    pos_p = item.get("positive_parts") or []
                    neg_p = item.get("negative_parts") or []
                    issue, _ = classify_crm_issue(txt, negative_clauses=neg_p)
                    prio = determine_crm_priority(sent, issue)["level"]
                    sents.append(sent)
                    confs.append(conf)
                    issues.append(issue)
                    prios.append(prio)
                    pos_parts_col.append(" / ".join(pos_p) if pos_p else "-")
                    neg_parts_col.append(" / ".join(neg_p) if neg_p else "-")

                df_res["ผลการประเมิน (ดี/ไม่ดี)"] = [good_bad_map.get(s, s) for s in sents]
                df_res["Predicted_Sentiment"] = sents
                df_res["ความมั่นใจ (%)"] = [round(c * 100, 1) for c in confs]
                df_res["จุดที่ชม"] = pos_parts_col
                df_res["จุดที่ติ"] = neg_parts_col
                df_res["ประเด็นปัญหาที่พบ"] = issues
                df_res["ระดับความเร่งด่วน"] = prios
                df_res["Issue_Category"] = issues
                df_res["CRM_Priority"] = prios

                pos_texts = [t for t, s in zip(raw_texts, sents) if s == "เชิงบวก"] + [
                    " ".join(item["positive_parts"]) for item in batch_results if item.get("positive_parts")
                ]
                neg_texts = [t for t, s in zip(raw_texts, sents) if s == "เชิงลบ"] + [
                    " ".join(item["negative_parts"]) for item in batch_results if item.get("negative_parts")
                ]
                top_pos_kw = extract_top_keywords(pos_texts, top_n=10)
                top_neg_kw = extract_top_keywords(neg_texts, top_n=10)

            elapsed_sec = time.time() - t_all
            st.session_state["batch_dashboard"] = {
                "df": df_res,
                "target_col": target_col,
                "elapsed": elapsed_sec,
                "top_pos_kw": top_pos_kw,
                "top_neg_kw": top_neg_kw,
                "retrain_info": retrain_info,
                "source_name": src_name,
            }

    # ---------------------------------------------------------
    # Persistent Executive Summary Dashboard
    # ---------------------------------------------------------
    dash = st.session_state.get("batch_dashboard")
    if dash is not None and not dash["df"].empty:
        df_done = dash["df"]
        t_col = dash["target_col"]
        elapsed = dash["elapsed"]
        top_pos_kw = dash["top_pos_kw"]
        top_neg_kw = dash["top_neg_kw"]
        rt_info = dash.get("retrain_info")

        st.divider()
        if rt_info:
            st.success(
                f"🧠 เทรนโมเดลใหม่ `{rt_info['model_name']}` สำเร็จ (Accuracy: {rt_info['accuracy']:.2%} | Macro F1: {rt_info['macro_f1']:.4f}) "
                f"และวิเคราะห์ {len(df_done):,} คอมเม้นเสร็จสิ้นใน {elapsed:.2f} วินาที!"
            )
        else:
            st.success(f"⚡ วิเคราะห์คอมเม้นทั้งหมด **{len(df_done):,} ข้อความ** เสร็จสมบูรณ์ภายใน **{elapsed:.2f} วินาที**!")

        n_total = len(df_done)
        n_pos = int((df_done["Predicted_Sentiment"] == "เชิงบวก").sum())
        n_mix = int((df_done["Predicted_Sentiment"] == "ก่ำกึ่ง (ผสม)").sum())
        n_neu = int((df_done["Predicted_Sentiment"] == "เชิงกลาง").sum())
        n_neg = int((df_done["Predicted_Sentiment"] == "เชิงลบ").sum())
        n_crit = int(df_done["CRM_Priority"].str.contains("วิกฤต|เร่งด่วน", na=False).sum())

        pct_pos = n_pos / n_total
        pct_mix = n_mix / n_total
        pct_neu = n_neu / n_total
        pct_neg = n_neg / n_total
        sat_denom = n_pos + n_neg
        sat_score = (n_pos / sat_denom * 100.0) if sat_denom > 0 else 50.0

        # Top negative issues (include both negative and mixed comments that contain complaints)
        neg_df = df_done[df_done["Predicted_Sentiment"] == "เชิงลบ"]
        complaint_df = df_done[df_done["Predicted_Sentiment"].isin(["เชิงลบ", "ก่ำกึ่ง (ผสม)"])]
        issue_counts = (
            complaint_df["Issue_Category"].value_counts()
            if not complaint_df.empty
            else df_done["Issue_Category"].value_counts()
        )
        specific_issues = issue_counts[~issue_counts.index.str.contains("ทั่วไป|ชมเชย", na=False)]
        top_issue_name = specific_issues.index[0] if not specific_issues.empty else (
            issue_counts.index[0] if not issue_counts.empty else "ไม่พบประเด็นปัญหาเฉพาะ"
        )
        top_issue_cnt = int(specific_issues.iloc[0]) if not specific_issues.empty else (
            int(issue_counts.iloc[0]) if not issue_counts.empty else 0
        )

        # Health Status & Auto Recommendation
        if pct_neg >= 0.40 or n_crit >= max(5, int(n_total * 0.25)):
            health_badge = "🔴 สถานะวิกฤต — ต้องเร่งแก้ไขด่วน"
            health_color = "#F07A8E"
            auto_action = (
                f"พบสัดส่วนคอมเม้นไม่ดีสูง ({pct_neg:.1%}) โดยเฉพาะเรื่อง <b>{top_issue_name}</b> ({top_issue_cnt:,} เคส) "
                f"แนะนำให้ทีม CRM ติดต่อกลับเคสวิกฤต {n_crit:,} รายการทันที และประสานงานฝ่ายที่เกี่ยวข้องเพื่อแก้ที่ต้นเหตุ"
            )
        elif pct_neg >= 0.20:
            health_badge = "🟡 ควรเฝ้าระวัง — มีจุดที่ต้องปรับปรุง"
            health_color = "#F2B65A"
            auto_action = (
                f"ภาพรวมอยู่ในเกณฑ์ปานกลาง แต่เริ่มมีข้อร้องเรียนเรื่อง <b>{top_issue_name}</b> ({top_issue_cnt:,} เคส) "
                f"ควรตรวจสอบเคสเร่งด่วน {n_crit:,} รายการและติดตามแนวโน้มรายสัปดาห์"
            )
        else:
            health_badge = "🟢 ภาพรวมดีเยี่ยม — ลูกค้าพึงพอใจสูง"
            health_color = "#4CC9A0"
            auto_action = (
                f"ลูกค้าส่วนใหญ่ให้ผลตอบรับที่ดี (Satisfaction Score {sat_score:.1f}%) "
                f"ควรรักษามาตรฐานการบริการและเก็บเคสเชิงลบจำนวน {n_neg:,} รายการมาปรับปรุงเพิ่มเติม"
            )

        # Tier 1: SUMMARY (KPI Cards first -> compact Executive Summary card)
        st.markdown("""
        <div class="lg-sec">
            <div class="lg-sec-head">
                <span class="lg-tag">SUMMARY</span>
                <span class="lg-sec-title">สรุปผลสำคัญ</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
        with kpi_col1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">คอมเม้นทั้งหมด</div>
                <div class="kpi-val">{n_total:,}</div>
                <div class="kpi-sub neutral">⚡ เสร็จใน {elapsed:.2f} วินาที</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">🟢 ดี (Positive)</div>
                <div class="kpi-val" style="color: #4CC9A0;">{n_pos:,}</div>
                <div class="kpi-sub">{pct_pos:.1%} ของทั้งหมด</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col3:
            st.markdown(f"""
            <div class="kpi-card" style="border-color: rgba(155, 135, 245, 0.45) !important;">
                <div class="kpi-label" style="color: {T["sent_mix_title"]};">🟣 ก่ำกึ่ง (Mixed)</div>
                <div class="kpi-val" style="color: {T["sent_mix_title"]};">{n_mix:,}</div>
                <div class="kpi-sub neutral">{pct_mix:.1%} มีทั้งชมและติ</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col4:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">🟡 ทั่วไป (Neutral)</div>
                <div class="kpi-val" style="color: #F2B65A;">{n_neu:,}</div>
                <div class="kpi-sub neutral">{pct_neu:.1%} ของทั้งหมด</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col5:
            st.markdown(f"""
            <div class="kpi-card" style="border-color: rgba(248, 113, 113, 0.5) !important;">
                <div class="kpi-label" style="color: #F07A8E;">🔴 ไม่ดี &amp; เร่งด่วน</div>
                <div class="kpi-val" style="color: #F07A8E;">{n_neg:,}</div>
                <div class="kpi-sub" style="color: #F07A8E;">{pct_neg:.1%} • 🚨 ด่วน {n_crit:,}</div>
            </div>
            """, unsafe_allow_html=True)

        # Compact scannable Executive Summary card
        top_pos_str = ", ".join([w for w, _ in top_pos_kw[:5]]) if top_pos_kw else "-"
        top_neg_str = ", ".join([w for w, _ in top_neg_kw[:5]]) if top_neg_kw else "-"
        pos_chips = "".join(
            f"<span class='lg-kw-chip' style='background:rgba(76,201,160,0.16); color:#4CC9A0;'>+ {w}</span>"
            for w, _ in top_pos_kw[:3]
        ) or "<span class='lg-muted'>-</span>"
        neg_chips = "".join(
            f"<span class='lg-kw-chip' style='background:rgba(240,122,142,0.16); color:#F07A8E;'>- {w}</span>"
            for w, _ in top_neg_kw[:3]
        ) or "<span class='lg-muted'>-</span>"

        st.markdown(f"""
        <div class="crm-box" style="border-left: 5px solid {health_color}; margin-top: 16px; margin-bottom: 10px;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                <div style="font-size: 17px; font-weight: 700; color: {T['text_primary']};">
                    🧠 สรุปสำหรับผู้บริหาร
                </div>
                <span class="crm-badge" style="background: {health_color}22; color: {health_color}; border: 1px solid {health_color}66; margin-bottom: 0;">
                    {health_badge} • คะแนนพึงพอใจ {sat_score:.1f}%
                </span>
            </div>
            <div class="lg-summary-grid">
                <div class="lg-mini-box">
                    <div class="lg-mini-lbl">ปัญหาหลักที่พบ</div>
                    <div class="lg-mini-val">{top_issue_name}</div>
                    <div class="lg-muted">{top_issue_cnt:,} ข้อความ</div>
                </div>
                <div class="lg-mini-box">
                    <div class="lg-mini-lbl">เคสเร่งด่วน &amp; ก่ำกึ่ง</div>
                    <div class="lg-mini-val" style="color: #F07A8E;">{n_crit:,} ด่วน • {n_mix:,} ก่ำกึ่ง</div>
                    <div class="lg-muted">ไม่ดี {n_neg:,} + มีจุดติปน {n_mix:,} รายการ</div>
                </div>
                <div class="lg-mini-box">
                    <div class="lg-mini-lbl">คำที่พูดถึงบ่อย</div>
                    <div>{pos_chips}{neg_chips}</div>
                </div>
            </div>
            <div class="lg-muted" style="color: {T['text_secondary']}; font-size: 13.5px;">
                💡 <b>คำแนะนำ:</b> {auto_action}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Tier 2: CHARTS
        st.markdown("""
        <div class="lg-sec">
            <div class="lg-sec-head">
                <span class="lg-tag">CHARTS</span>
                <span class="lg-sec-title">กราฟวิเคราะห์</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Charts Row 1: Sentiment Share & Issue Breakdown
        g_col1, g_col2 = st.columns(2)
        with g_col1:
            fig_pie_b = px.pie(
                df_done,
                names="ผลการประเมิน (ดี/ไม่ดี)",
                title="<b>สัดส่วนคอมเม้น (ดี vs ก่ำกึ่ง vs ทั่วไป vs ไม่ดี)</b>",
                color="ผลการประเมิน (ดี/ไม่ดี)",
                hole=0.5,
                color_discrete_map={
                    "🟢 ดี (Positive)": "#4CC9A0",
                    "🟣 ก่ำกึ่ง (Mixed)": "#9B87F5",
                    "🟡 ทั่วไป (Neutral)": "#F2B65A",
                    "🔴 ไม่ดี (Negative)": "#F07A8E",
                },
            )
            fig_pie_b.update_layout(
                height=320,
                margin=dict(t=45, b=20, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=T["text_primary"], family=T["plotly_font"]),
                title_font=dict(color=T["text_primary"]),
                legend=dict(font=dict(color=T["text_primary"])),
            )
            st.plotly_chart(fig_pie_b, use_container_width=True)

        with g_col2:
            df_issue_c = df_done["Issue_Category"].value_counts().reset_index()
            df_issue_c.columns = ["Issue", "Count"]
            fig_bar_i = px.bar(
                df_issue_c,
                x="Count",
                y="Issue",
                orientation="h",
                title="<b>ประเด็นที่พบมากที่สุด</b>",
                color="Count",
                color_continuous_scale=["#FDE2E7", "#F07A8E"],
            )
            fig_bar_i.update_layout(
                height=320,
                margin=dict(t=45, b=20, l=10, r=10),
                yaxis=dict(autorange="reversed", tickfont=dict(color=T["text_primary"])),
                xaxis=dict(showgrid=True, gridcolor=T["chart_grid"], tickfont=dict(color=T["chart_tick"])),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=T["text_primary"], family=T["plotly_font"]),
                title_font=dict(color=T["text_primary"]),
            )
            st.plotly_chart(fig_bar_i, use_container_width=True)

        # Charts Row 1.5: Platform / Channel Breakdown (when platform column exists)
        platform_col = _detect_platform_column(df_done.columns)
        if platform_col is not None:
            df_plat_src = df_done.copy()
            df_plat_src[platform_col] = df_plat_src[platform_col].fillna("ไม่ระบุ").astype(str).str.strip()
            df_plat_src = df_plat_src[df_plat_src[platform_col] != ""]
            if not df_plat_src.empty:
                p_col1, p_col2 = st.columns(2)
                with p_col1:
                    df_plat_counts = df_plat_src[platform_col].value_counts().reset_index()
                    df_plat_counts.columns = ["แพลตฟอร์ม", "จำนวน"]
                    fig_plat_pie = px.pie(
                        df_plat_counts,
                        names="แพลตฟอร์ม",
                        values="จำนวน",
                        title="<b>สัดส่วนคอมเม้นตามแพลตฟอร์ม (Platform)</b>",
                        color="แพลตฟอร์ม",
                        hole=0.5,
                        color_discrete_map={
                            "Shopee": "#FB923C",
                            "Lazada": "#8E8CF5",
                            "TikTok Shop": "#F472B6",
                            "LINE OA": "#4CC9A0",
                            "Facebook Live": "#60A5FA",
                        },
                    )
                    fig_plat_pie.update_traces(textposition="inside", textinfo="percent+label")
                    fig_plat_pie.update_layout(
                        height=320,
                        margin=dict(t=45, b=20, l=10, r=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color=T["text_primary"], family=T["plotly_font"]),
                        title_font=dict(color=T["text_primary"]),
                        legend=dict(font=dict(color=T["text_primary"])),
                    )
                    st.plotly_chart(fig_plat_pie, use_container_width=True)

                with p_col2:
                    df_plat_sent = (
                        df_plat_src.groupby([platform_col, "ผลการประเมิน (ดี/ไม่ดี)"])
                        .size()
                        .reset_index(name="จำนวน")
                    )
                    fig_plat_bar = px.bar(
                        df_plat_sent,
                        x="จำนวน",
                        y=platform_col,
                        color="ผลการประเมิน (ดี/ไม่ดี)",
                        orientation="h",
                        barmode="stack",
                        title="<b>อารมณ์คอมเม้นแยกตามแพลตฟอร์ม</b>",
                        color_discrete_map={
                            "🟢 ดี (Positive)": "#4CC9A0",
                            "🟣 ก่ำกึ่ง (Mixed)": "#9B87F5",
                            "🟡 ทั่วไป (Neutral)": "#F2B65A",
                            "🔴 ไม่ดี (Negative)": "#F07A8E",
                        },
                    )
                    fig_plat_bar.update_layout(
                        height=320,
                        margin=dict(t=45, b=20, l=10, r=10),
                        yaxis=dict(
                            title="",
                            categoryorder="total ascending",
                            tickfont=dict(color=T["text_primary"]),
                        ),
                        xaxis=dict(showgrid=True, gridcolor=T["chart_grid"], tickfont=dict(color=T["chart_tick"])),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color=T["text_primary"], family=T["plotly_font"]),
                        title_font=dict(color=T["text_primary"]),
                        legend=dict(title="", orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5, font=dict(color=T["text_primary"])),
                    )
                    st.plotly_chart(fig_plat_bar, use_container_width=True)

        # Charts Row 2 (Secondary): Top Keywords in Good vs Bad Comments
        st.markdown("""
        <div class="lg-sec" style="margin: 8px 0 6px;">
            <div class="lg-sec-head">
                <span class="lg-tag sec">KEYWORDS</span>
                <span class="lg-muted" style="font-weight: 700;">คำสำคัญที่พบบ่อย (ข้อมูลเสริม)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        kw_col1, kw_col2 = st.columns(2)
        with kw_col1:
            if top_pos_kw:
                df_kw_pos = pd.DataFrame(top_pos_kw, columns=["คำสำคัญ", "ความถี่"])
                fig_kw_pos = px.bar(
                    df_kw_pos,
                    x="ความถี่",
                    y="คำสำคัญ",
                    orientation="h",
                    title="<b>🟢 คำที่พบบ่อยในคอมเม้นดี</b>",
                    color_discrete_sequence=["#4CC9A0"],
                )
                fig_kw_pos.update_layout(
                    height=280,
                    margin=dict(t=42, b=15, l=10, r=10),
                    yaxis=dict(autorange="reversed", tickfont=dict(color=T["text_primary"])),
                    xaxis=dict(showgrid=True, gridcolor=T["chart_grid"], tickfont=dict(color=T["chart_tick"])),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=T["text_primary"], family=T["plotly_font"]),
                    title_font=dict(color=T["text_primary"]),
                )
                st.plotly_chart(fig_kw_pos, use_container_width=True)
            else:
                st.info("ไม่พบคำสำคัญในคอมเม้นเชิงบวก")

        with kw_col2:
            if top_neg_kw:
                df_kw_neg = pd.DataFrame(top_neg_kw, columns=["คำสำคัญ", "ความถี่"])
                fig_kw_neg = px.bar(
                    df_kw_neg,
                    x="ความถี่",
                    y="คำสำคัญ",
                    orientation="h",
                    title="<b>🔴 คำที่พบบ่อยในคอมเม้นไม่ดี</b>",
                    color_discrete_sequence=["#F07A8E"],
                )
                fig_kw_neg.update_layout(
                    height=280,
                    margin=dict(t=42, b=15, l=10, r=10),
                    yaxis=dict(autorange="reversed", tickfont=dict(color=T["text_primary"])),
                    xaxis=dict(showgrid=True, gridcolor=T["chart_grid"], tickfont=dict(color=T["chart_tick"])),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=T["text_primary"], family=T["plotly_font"]),
                    title_font=dict(color=T["text_primary"]),
                )
                st.plotly_chart(fig_kw_neg, use_container_width=True)
            else:
                st.info("ไม่พบคำสำคัญในคอมเม้นเชิงลบ")

        # Tier 3: DETAILS & EXPORT
        st.markdown("""
        <div class="lg-sec">
            <div class="lg-sec-head">
                <span class="lg-tag">DETAILS &amp; EXPORT</span>
                <span class="lg-sec-title">ตารางคอมเม้น &amp; ส่งออกรายงาน</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        if platform_col is not None:
            f_col1, f_col2, f_col3, f_col4 = st.columns([1, 1.15, 0.95, 1.35])
        else:
            f_col1, f_col2, f_col4 = st.columns([1, 1.2, 1.5])
            f_col3 = None

        with f_col1:
            flt_sent = st.selectbox(
                "กรองตามผล ดี/ไม่ดี:",
                ["ทั้งหมด", "🔴 ไม่ดี (Negative)", "🟣 ก่ำกึ่ง (Mixed)", "🟢 ดี (Positive)", "🟡 ทั่วไป (Neutral)"],
                key="dash_flt_sent",
            )
        with f_col2:
            issue_opts = ["ทั้งหมด"] + sorted(df_done["Issue_Category"].unique().tolist())
            flt_issue = st.selectbox("กรองตามประเด็นปัญหา:", issue_opts, key="dash_flt_issue")

        flt_platform = "ทั้งหมด"
        if f_col3 is not None:
            with f_col3:
                plat_opts = ["ทั้งหมด"] + sorted(df_done[platform_col].fillna("ไม่ระบุ").astype(str).unique().tolist())
                flt_platform = st.selectbox("กรองตามแพลตฟอร์ม:", plat_opts, key="dash_flt_plat")

        with f_col4:
            flt_kw = st.text_input("ค้นหาคำในคอมเม้น:", placeholder="พิมพ์คำค้นหา เช่น ส่งช้า, พัง, ดีมาก...", key="dash_flt_kw")

        df_view = df_done.copy()
        if flt_sent != "ทั้งหมด":
            df_view = df_view[df_view["ผลการประเมิน (ดี/ไม่ดี)"] == flt_sent]
        if flt_issue != "ทั้งหมด":
            df_view = df_view[df_view["Issue_Category"] == flt_issue]
        if platform_col is not None and flt_platform != "ทั้งหมด":
            df_view = df_view[df_view[platform_col].fillna("ไม่ระบุ").astype(str) == flt_platform]
        if flt_kw.strip():
            df_view = df_view[df_view[t_col].astype(str).str.contains(flt_kw.strip(), case=False, na=False)]

        st.caption(f"แสดงผล **{len(df_view):,}** จากทั้งหมด {n_total:,} คอมเม้น")
        display_cols = [c for c in ["Source_File", "ช่องทาง", "หมวดสินค้า", t_col, "ผลการประเมิน (ดี/ไม่ดี)", "ความมั่นใจ (%)", "จุดที่ชม", "จุดที่ติ", "ประเด็นปัญหาที่พบ", "ระดับความเร่งด่วน"] if c in df_view.columns]
        st.dataframe(df_view[display_cols] if display_cols else df_view, use_container_width=True, height=360)

        # Export Buttons Row
        summary_txt = (
            f"=== Executive AI Sentiment Summary Report ===\n"
            f"Source: {dash['source_name']}\n"
            f"Total Comments Analyzed: {n_total:,} (in {elapsed:.2f}s)\n"
            f"Overall Status: {health_badge}\n"
            f"Satisfaction Score: {sat_score:.1f}%\n\n"
            f"- Good (Positive):  {n_pos:,} ({pct_pos:.1%})\n"
            f"- Mixed (ก่ำกึ่ง):  {n_mix:,} ({pct_mix:.1%})\n"
            f"- Neutral:          {n_neu:,} ({pct_neu:.1%})\n"
            f"- Bad (Negative):   {n_neg:,} ({pct_neg:.1%})\n"
            f"- Urgent/Critical CRM Cases: {n_crit:,}\n"
            f"- Top Issue: {top_issue_name} ({top_issue_cnt:,} cases)\n"
            f"- Top Positive Keywords: {top_pos_str}\n"
            f"- Top Negative Keywords: {top_neg_str}\n"
        )

        exp_c1, exp_c2, exp_c3 = st.columns(3)
        with exp_c1:
            st.download_button(
                "📥 ผลทั้งหมด (.csv)",
                data=df_done.to_csv(index=False).encode("utf-8-sig"),
                file_name="crm_sentiment_all_results.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )
        with exp_c2:
            st.download_button(
                f"🚨 เฉพาะคอมเม้นไม่ดี ({n_neg:,})",
                data=neg_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="crm_negative_cases_urgent.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with exp_c3:
            st.download_button(
                "📝 สรุปผู้บริหาร (.txt)",
                data=summary_txt.encode("utf-8-sig"),
                file_name="executive_sentiment_summary.txt",
                mime="text/plain",
                use_container_width=True,
            )

# =========================================================
# TAB 4: Dataset Explorer (Reference Tool)
# =========================================================
with tab_explore:
    st.markdown("""
    <div class="lg-sec" style="margin-top: 2px;">
        <div class="lg-sec-head">
            <span class="lg-tag sec">REFERENCE</span>
            <span class="lg-sec-title">คลังข้อมูลฝึก AI</span>
        </div>
        <div class="lg-sec-sub">เมนูเสริมสำหรับค้นหาและดูตัวอย่างรีวิวภาษาไทยที่ใช้สอนโมเดล</div>
    </div>
    """, unsafe_allow_html=True)
    
    df_train_explore = load_train_data()
    custom_explore_path = os.path.join(BASE_DIR, "data", "custom_reviews.csv")
    if os.path.exists(custom_explore_path):
        try:
            df_custom_ex = pd.read_csv(custom_explore_path)
            if {"review_text", "sentiment_th"}.issubset(df_custom_ex.columns):
                df_train_explore = pd.concat([df_custom_ex[["review_text", "sentiment_th"]], df_train_explore], ignore_index=True)
        except Exception:
            pass

    if not df_train_explore.empty:
        c_filter1, c_filter2 = st.columns([1, 2])
        with c_filter1:
            f_sent = st.selectbox("เลือกดูตามกลุ่มความรู้สึก:", ["ทั้งหมด", "เชิงบวก", "เชิงกลาง", "เชิงลบ"])
        with c_filter2:
            search_txt = st.text_input("ค้นหาคำในรีวิว:", placeholder="พิมพ์คำที่อยากค้นหา เช่น ขนส่ง, ส่งช้า, พัง, คุณภาพ, แอดมิน...")
            
        df_filtered = df_train_explore
        if f_sent != "ทั้งหมด":
            df_filtered = df_filtered[df_filtered["sentiment_th"] == f_sent]
        if search_txt.strip():
            df_filtered = df_filtered[df_filtered["review_text"].astype(str).str.contains(search_txt.strip(), case=False, na=False)]

        ex_pos = int((df_filtered["sentiment_th"] == "เชิงบวก").sum())
        ex_neu = int((df_filtered["sentiment_th"] == "เชิงกลาง").sum())
        ex_neg = int((df_filtered["sentiment_th"] == "เชิงลบ").sum())
        st.markdown(
            f"พบรีวิวที่ตรงกับเงื่อนไข **{len(df_filtered):,}** ข้อความ — "
            f"🟢 ดี: **{ex_pos:,}** | 🟡 ทั่วไป: **{ex_neu:,}** | 🔴 ไม่ดี: **{ex_neg:,}**"
        )
        st.dataframe(
            df_filtered[["review_text", "sentiment_th"]].rename(columns={
                "review_text": "ข้อความรีวิว (Review Text)",
                "sentiment_th": "กลุ่มความรู้สึก"
            }),
            use_container_width=True,
            height=380
        )
    else:
        st.warning("ไม่พบไฟล์คลังข้อมูลรีวิวในโฟลเดอร์ `data/`")

# =========================================================
# TAB 3: Backend AI Model Trainer (Admin / Optional)
# =========================================================
with tab_train:
    st.markdown("""
    <div class="lg-sec" style="margin-top: 2px;">
        <div class="lg-sec-head">
            <span class="lg-tag sec">ADMIN</span>
            <span class="lg-sec-title">ตั้งค่าและเทรนโมเดล AI หลังบ้าน</span>
        </div>
        <div class="lg-sec-sub">สำหรับผู้ดูแลหรือผู้ที่ต้องการสอน AI เพิ่ม — ผู้ใช้ทั่วไปไม่จำเป็นต้องปรับส่วนนี้</div>
    </div>
    """, unsafe_allow_html=True)

    active_metrics = load_metrics() or {}
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">โมเดลที่ใช้งานอยู่</div>
            <div class="kpi-val" style="font-size: 18px; line-height: 1.35;">{active_metrics.get("model_name", "TF-IDF + Logistic Regression")}</div>
            <div class="kpi-sub neutral">อัปเดตล่าสุด: {active_metrics.get("trained_at", "Baseline")}</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col2:
        acc_val = active_metrics.get("accuracy", 0.0)
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">ความแม่นยำรวม (Accuracy)</div>
            <div class="kpi-val" style="color: {T["accent"]};">{acc_val:.2%}</div>
            <div class="kpi-sub">สัดส่วนที่ AI ทายถูกบนชุดทดสอบ</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col3:
        f1_val = active_metrics.get("macro_f1", 0.0)
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">ความสมดุล (Macro F1)</div>
            <div class="kpi-val" style="color: #4CC9A0;">{f1_val:.4f}</div>
            <div class="kpi-sub neutral">ความสมดุลทั้ง 3 กลุ่ม (ดี/กลาง/ไม่ดี)</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">ข้อมูลที่ใช้สอน / ทดสอบ</div>
            <div class="kpi-val" style="font-size: 24px;">{active_metrics.get("train_samples", 0):,} / {active_metrics.get("test_samples", 0):,}</div>
            <div class="kpi-sub neutral">จำนวนข้อความในคลัง</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    train_template_df = pd.DataFrame({
        "comment_text": [
            "ของจึ้งมากแม่ ตรงปกไม่จกตา แพ็คของดีเว่อร์ เต็มสิบไม่หักเลยจ้า",
            "ส่งไวแบบติดจรวด ของแทร่แน่นอนร้านนี้ อวยยศให้เลย",
            "งานต๊าชมาก สีสวยละมุนตรงปก คุ้มเกิ๊นเมื่อเทียบกับราคาที่จ่าย",
            "สินค้าคุณภาพดีมาก มีของแถมให้ด้วย แอดมินตอบไวใส่ใจสุดๆ",
            "งานบ้งมาก จกตาสุดๆ ไม่ตรงปกเลยสักนิด ผิดหวังมาก เสียดายเงิน",
            "แอดมินดองแชทข้ามวัน ช็อตฟีลเกิ๊น ไม่รับผิดชอบเลย",
            "ส่งช้าเกิ๊น กล่องบุบยับเยิน ของข้างในพังตุยใช้งานไม่ได้",
            "ร้านแกงมาก สั่งสีครีมแต่ส่งสีดำมาให้ นอยอ่า ไม่โอเคเลย",
            "ได้รับของเรียบร้อยแล้วครับ ยังไม่ได้ลองเปิดใช้งาน",
            "พัสดุถึงแล้ว ของครบตามที่สั่ง ปกติทั่วไป",
            "สอบถามหน่อยครับ รุ่นนี้ใช้กับหัวชาร์จ 65W ได้ไหม",
            "จัดส่งตามเวลาปกติ ประมาณ 3 วันได้รับของค่ะ",
        ],
        "sentiment": ["ดี", "ดี", "ดี", "ดี", "ไม่ดี", "ไม่ดี", "ไม่ดี", "ไม่ดี", "ทั่วไป", "ทั่วไป", "ทั่วไป", "ทั่วไป"],
    })
    train_template_bytes = train_template_df.to_csv(index=False).encode("utf-8-sig")

    tr_col_left, tr_col_right = st.columns([1.15, 1], gap="large")

    with tr_col_left:
        st.markdown("""
        <div class="lg-sec" style="margin-top: 2px;">
            <div class="lg-sec-head">
                <span class="lg-tag sec">STEP 1</span>
                <span class="lg-sec-title" style="font-size: 16px;">เลือกข้อมูลสอน AI</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        data_source = st.radio(
            "เลือกรูปแบบข้อมูลสอน:",
            [
                "ใช้คลังข้อมูลหลักของระบบ (แนะนำ)",
                "เพิ่มข้อมูลร้านคุณร่วมกับคลังหลัก",
                "สอนใหม่ทั้งหมดจากไฟล์ที่อัปโหลด",
            ],
            index=0,
            help="หากเพิ่งเริ่มต้นหรือแค่อยากลองเปลี่ยนสมองกล AI สามารถเลือกข้อแรกแล้วกดเทรนได้ทันที",
        )

        custom_train_df = None
        save_custom_to_disk = False
        custom_test_ratio = 0.2

        if data_source != "ใช้คลังข้อมูลหลักของระบบ (แนะนำ)":
            st.download_button(
                "📄 โหลดไฟล์ตัวอย่างสำหรับสอน AI (.csv)",
                data=train_template_bytes,
                file_name="sample_training_data.csv",
                mime="text/csv",
                help="ไฟล์สอน AI ต้องมีอย่างน้อย 2 คอลัมน์: ข้อความ และคำตอบ (ใส่เป็น ดี / ไม่ดี / ทั่วไป หรือ เชิงบวก / เชิงลบ / เชิงกลาง ก็ได้)",
            )
            train_csv = st.file_uploader(
                "อัปโหลดไฟล์ .csv / .xlsx (มีคอลัมน์ข้อความ + คำตอบ)",
                type=["csv", "xlsx"],
                key="trainer_csv_upload",
            )
            if train_csv is not None:
                try:
                    raw_custom = _read_uploaded_comment_files([train_csv])
                except Exception as exc:
                    raw_custom = pd.DataFrame()
                    st.error(f"❌ อ่านไฟล์ไม่สำเร็จ ({exc})")

                if not raw_custom.empty and len(raw_custom.columns) >= 2:
                    st.dataframe(raw_custom.head(3), use_container_width=True)
                    default_t_idx = _detect_comment_column(raw_custom.columns)
                    default_l_idx = _detect_label_column(raw_custom.columns, exclude_col=raw_custom.columns[default_t_idx])

                    map_c1, map_c2 = st.columns(2)
                    with map_c1:
                        text_col = st.selectbox("คอลัมน์ข้อความคอมเม้น:", raw_custom.columns, index=default_t_idx, key="tr_text_col")
                    with map_c2:
                        label_col = st.selectbox("คอลัมน์คำตอบ (ดี / ไม่ดี / ทั่วไป):", raw_custom.columns, index=default_l_idx, key="tr_label_col")

                    custom_train_df = pd.DataFrame({
                        "review_text": raw_custom[text_col].astype(str),
                        "sentiment_th": raw_custom[label_col].apply(_normalize_sentiment_label),
                    })
                    valid_classes = {"เชิงบวก", "เชิงกลาง", "เชิงลบ"}
                    custom_train_df = custom_train_df[custom_train_df["sentiment_th"].isin(valid_classes)].dropna()
                    st.caption(
                        f"✅ พบข้อมูลที่ตรงกลุ่ม (`ดี/เชิงบวก`, `ทั่วไป/เชิงกลาง`, `ไม่ดี/เชิงลบ`) จำนวน **{len(custom_train_df):,}** แถว"
                    )

                    if data_source == "เพิ่มข้อมูลร้านคุณร่วมกับคลังหลัก":
                        save_custom_to_disk = st.checkbox(
                            "บันทึกข้อมูลใหม่เก็บสะสมไว้ในคลังหลังบ้านถาวร",
                            value=True,
                            help="เมื่อบันทึกไว้ ข้อมูลชุดนี้จะถูกจำไว้ใช้ในการเทรนครั้งถัดๆ ไปด้วย",
                        )
                    else:
                        custom_test_ratio = st.slider(
                            "แบ่งข้อมูลไว้ทดสอบความแม่นยำ (%):",
                            min_value=10,
                            max_value=40,
                            value=20,
                            step=5,
                            help="ระบบจะแบ่งข้อมูลส่วนหนึ่งไว้ตรวจข้อสอบ เพื่อวัดว่า AI ทายแม่นแค่ไหน",
                        ) / 100.0
                elif not raw_custom.empty:
                    st.warning("⚠️ ไฟล์สำหรับสอน AI ต้องมีอย่างน้อย 2 คอลัมน์ (คอลัมน์ข้อความ และคอลัมน์คำตอบ ดี/ไม่ดี/ทั่วไป)")

    with tr_col_right:
        st.markdown("""
        <div class="lg-sec" style="margin-top: 2px;">
            <div class="lg-sec-head">
                <span class="lg-tag sec">STEP 2</span>
                <span class="lg-sec-title" style="font-size: 16px;">เลือกรูปแบบสมองกล AI</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        algo_descriptions = {
            "Logistic Regression (Balanced)": "Logistic Regression — แนะนำ (สมดุล แม่นยำ เข้าใจบริบทดี)",
            "LinearSVC (Calibrated)": "LinearSVC — เก่งกับข้อความยาวและคำศัพท์หลากหลาย",
            "Multinomial Naive Bayes": "Naive Bayes — เทรนเร็วที่สุด เหมาะกับไฟล์ขนาดใหญ่",
            "Random Forest (Balanced)": "Random Forest — ใช้ต้นไม้ตัดสินใจหลายต้นช่วยโหวตคำตอบ",
        }
        selected_model_type = st.selectbox(
            "รูปแบบสมองกล AI:",
            SUPPORTED_MODEL_TYPES,
            index=0,
            format_func=lambda x: algo_descriptions.get(x, x),
            help="หากไม่แน่ใจ แนะนำให้ใช้ตัวเลือกแรก (Logistic Regression)",
        )

        with st.expander("⚙️ ตั้งค่าขั้นสูง (ไม่จำเป็นต้องปรับ — ระบบตั้งค่าที่เหมาะสมไว้ให้แล้ว)"):
            max_features_val = st.slider(
                "จำนวนคำศัพท์ที่ให้ AI จดจำสูงสุด:",
                min_value=2000,
                max_value=20000,
                value=8000,
                step=1000,
                help="ยิ่งเยอะยิ่งจำคำศัพท์ได้ละเอียดขึ้น แต่อาจใช้เวลาเทรนนานขึ้นเล็กน้อย (ค่าแนะนำ: 8,000)",
            )
            ngram_choice = st.selectbox(
                "รูปแบบการอ่านคำ:",
                ["(1, 2) อ่านทั้งคำเดี่ยวและคำคู่ (แนะนำ)", "(1, 1) อ่านเฉพาะคำเดี่ยว"],
                index=0,
                help="การอ่านคำคู่ช่วยให้เข้าใจคำปฏิเสธได้ดีขึ้น เช่น 'ไม่' + 'ดี'",
            )
            ngram_val = (1, 2) if ngram_choice.startswith("(1, 2)") else (1, 1)

            c_val = 1.0
            n_estimators_val = 100
            if selected_model_type == "Random Forest (Balanced)":
                n_estimators_val = st.slider(
                    "จำนวนต้นไม้ตัดสินใจ (n_estimators):",
                    min_value=50,
                    max_value=300,
                    value=100,
                    step=50,
                    help="จำนวนต้นไม้ที่ช่วยกันโหวตผล ยิ่งมากยิ่งเสถียรแต่ใช้เวลาเทรนนานขึ้น (ค่าแนะนำ: 100)",
                )
            elif selected_model_type != "Multinomial Naive Bayes":
                c_val = st.slider(
                    "ความละเอียดในการปรับสมดุลโมเดล (C):",
                    min_value=0.1,
                    max_value=5.0,
                    value=1.0,
                    step=0.1,
                    help="ค่าน้อย = เน้นภาพรวมไม่จำลึกเกินไป, ค่ามาก = จำรายละเอียดสูง (ค่าแนะนำ: 1.0)",
                )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    start_train_btn = st.button(
        "🚀 เริ่มเทรนโมเดล AI และเปิดใช้งานทันที",
        type="primary",
        use_container_width=True,
    )

    if start_train_btn:
        custom_store_path = os.path.join(BASE_DIR, "data", "custom_reviews.csv")
        ready_to_train = True
        df_tr_run = pd.DataFrame()
        df_te_run = pd.DataFrame()

        if data_source == "ใช้คลังข้อมูลหลักของระบบ (แนะนำ)":
            df_tr_run = load_train_data()
            df_te_run = load_test_data()
            if os.path.exists(custom_store_path):
                df_extra = pd.read_csv(custom_store_path)
                df_tr_run = pd.concat([df_tr_run, df_extra[["review_text", "sentiment_th"]]], ignore_index=True)
        elif data_source == "เพิ่มข้อมูลร้านคุณร่วมกับคลังหลัก":
            if custom_train_df is None or custom_train_df.empty:
                st.error("⚠️ กรุณาอัปโหลดไฟล์ที่มีข้อมูลคอลัมน์ข้อความและคำตอบ (ดี / ไม่ดี / ทั่วไป) ให้ถูกต้องก่อนเริ่มเทรน")
                ready_to_train = False
            else:
                if save_custom_to_disk:
                    if os.path.exists(custom_store_path):
                        prev_custom = pd.read_csv(custom_store_path)
                        merged_custom = pd.concat([prev_custom, custom_train_df], ignore_index=True).drop_duplicates()
                    else:
                        merged_custom = custom_train_df.drop_duplicates()
                    merged_custom.to_csv(custom_store_path, index=False, encoding="utf-8-sig")

                base_train = load_train_data()
                df_te_run = load_test_data()
                if os.path.exists(custom_store_path):
                    df_extra = pd.read_csv(custom_store_path)
                    df_tr_run = pd.concat([base_train, df_extra[["review_text", "sentiment_th"]]], ignore_index=True)
                else:
                    df_tr_run = pd.concat([base_train, custom_train_df], ignore_index=True)
        else:
            if custom_train_df is None or len(custom_train_df) < 15:
                st.error("⚠️ การสอนใหม่ทั้งหมดต้องใช้ข้อมูลอย่างน้อย 15 ข้อความขึ้นไป (แนะนำให้โหลดไฟล์ตัวอย่างไปดูรูปแบบ หรือใช้ตัวเลือกสอนร่วมกับคลังหลัก)")
                ready_to_train = False
            elif custom_train_df["sentiment_th"].nunique() < 2:
                st.error("⚠️ ข้อมูลที่อัปโหลดต้องมีคำตอบอย่างน้อย 2 กลุ่มขึ้นไป (เช่น มีทั้งคอมเม้น 'ดี' และ 'ไม่ดี') เพื่อให้ AI แยกแยะได้")
                ready_to_train = False
            else:
                strat_col = custom_train_df["sentiment_th"] if custom_train_df["sentiment_th"].value_counts().min() >= 2 else None
                df_tr_run, df_te_run = train_test_split(
                    custom_train_df,
                    test_size=custom_test_ratio,
                    random_state=42,
                    stratify=strat_col,
                )
                if selected_model_type == "LinearSVC (Calibrated)" and df_tr_run["sentiment_th"].value_counts().min() < 3:
                    st.error("⚠️ รูปแบบ LinearSVC (Calibrated) ต้องมีข้อมูลในแต่ละกลุ่มอย่างน้อย 3-4 แถว กรุณาเพิ่มข้อมูลหรือเปลี่ยนเป็น Logistic Regression")
                    ready_to_train = False

        if ready_to_train:
            t_start = time.time()
            with st.spinner("⚙️ ระบบหลังบ้านกำลังตัดคำภาษาไทยและสอนโมเดล AI (อาจใช้เวลา 5–15 วินาที)..."):
                _, new_results = train_and_evaluate(
                    df_tr_run,
                    df_te_run,
                    save_artifacts=True,
                    model_type=selected_model_type,
                    max_features=max_features_val,
                    ngram_range=ngram_val,
                    c_value=c_val,
                    n_estimators=n_estimators_val,
                )
                get_model.clear()
                get_overview.clear()
            elapsed = time.time() - t_start

            st.success(
                f"✅ เทรนและเปิดใช้งานโมเดลใหม่สำเร็จภายใน {elapsed:.2f} วินาที! "
                f"(ความแม่นยำ: {new_results['accuracy']:.2%} | ความสมดุล F1: {new_results['macro_f1']:.4f})"
            )

            res_c1, res_c2 = st.columns([1.1, 1], gap="large")
            with res_c1:
                st.markdown("##### 📋 ผลคะแนนความแม่นยำแยกตามกลุ่ม")
                rep = new_results["classification_report"]
                rep_rows = []
                for cls_name in new_results["classes"]:
                    if cls_name in rep:
                        rep_rows.append({
                            "กลุ่มความรู้สึก": cls_name,
                            "ความแม่นเวลาทายกลุ่มนี้": f"{rep[cls_name]['precision']:.2%}",
                            "เก็บตกครบถ้วน": f"{rep[cls_name]['recall']:.2%}",
                            "คะแนนรวม (F1)": f"{rep[cls_name]['f1-score']:.4f}",
                            "จำนวนข้อสอบ": int(rep[cls_name]["support"]),
                        })
                st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)

            with res_c2:
                st.markdown("##### 🎯 ตารางเปรียบเทียบผลทายกับเฉลย (Confusion Matrix)")
                cm_arr = np.array(new_results["confusion_matrix"])
                cm_labels = new_results["classes"]
                fig_cm = px.imshow(
                    cm_arr,
                    x=cm_labels,
                    y=cm_labels,
                    text_auto=True,
                    color_continuous_scale=["#231E46", "#A5A3FF"] if is_dark else ["#EEF0FF", "#8E8CF5"],
                    labels=dict(x="ผลที่ AI ทาย", y="เฉลยจริง", color="จำนวน"),
                )
                fig_cm.update_layout(
                    height=300,
                    margin=dict(t=10, b=10, l=10, r=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=T["text_primary"], family=T["plotly_font"]),
                )
                st.plotly_chart(fig_cm, use_container_width=True)
                st.caption("💡 ยิ่งตัวเลขในแนวทแยง (ซ้ายบน → ขวาล่าง) สูง แสดงว่า AI ทายตรงตามเฉลยมาก")

# ---------------------------------------------------------
# Liquid Glass Interaction Layer (spotlight, tilt, ripple)
# ---------------------------------------------------------
components.html("""
<script>
(function () {
  var P = window.parent, D = P && P.document;
  if (!D) return;
  var oldGlow = D.getElementById('lg-cursor-glow');
  if (oldGlow && oldGlow.parentNode) oldGlow.parentNode.removeChild(oldGlow);
  if (P.__lgFxInstalled) return;
  P.__lgFxInstalled = true;
  if (P.matchMedia && P.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

  var SPOT = '.kpi-card, .crm-box, .sentiment-card, .hero-container, [data-testid="stFileUploaderDropzone"]';
  var TILT = '.kpi-card, .hero-container, .sentiment-card';
  var BTN  = '.stButton button, .stDownloadButton button';
  var x = 0, y = 0, target = null, tilted = null, raf = 0;

  function frame() {
    raf = 0;
    if (!target || !target.closest) return;
    var s = target.closest(SPOT);
    if (s) {
      var r = s.getBoundingClientRect();
      s.style.setProperty('--mx', (x - r.left) + 'px');
      s.style.setProperty('--my', (y - r.top) + 'px');
    }
    var t = target.closest(TILT);
    if (tilted && tilted !== t) { tilted.style.transform = ''; }
    if (t) {
      var b = t.getBoundingClientRect();
      var px = (x - b.left) / b.width - 0.5, py = (y - b.top) / b.height - 0.5;
      var m = t.classList.contains('hero-container') ? 2.2 : 6;
      t.style.transform = 'perspective(1000px) rotateX(' + (-py * m).toFixed(2) + 'deg) rotateY(' + (px * m).toFixed(2) + 'deg) translateY(-3px)';
    }
    tilted = t;
  }

  D.addEventListener('mousemove', function (e) {
    x = e.clientX; y = e.clientY; target = e.target;
    if (!raf) raf = P.requestAnimationFrame(frame);
  }, { passive: true });

  D.documentElement.addEventListener('mouseleave', function () {
    if (tilted) { tilted.style.transform = ''; tilted = null; }
  });

  D.addEventListener('pointerdown', function (e) {
    var btn = e.target && e.target.closest ? e.target.closest(BTN) : null;
    if (!btn) return;
    var r = btn.getBoundingClientRect();
    var rip = D.createElement('span');
    rip.className = 'lg-ripple';
    rip.style.left = (e.clientX - r.left) + 'px';
    rip.style.top = (e.clientY - r.top) + 'px';
    btn.appendChild(rip);
    P.setTimeout(function () { if (rip.parentNode) rip.parentNode.removeChild(rip); }, 750);
  }, { passive: true });
})();
</script>
""", height=0)

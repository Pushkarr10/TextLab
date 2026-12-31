"""Minimalist Linear/Notion-inspired design system for TextLab (dark & light themes)."""
from __future__ import annotations

import streamlit as st


def apply_styles(dark: bool = True) -> None:
    if dark:
        bg = "#0e1014"
        sidebar = "#12151b"
        surface = "#161920"
        border = "#232833"
        text = "#e4e7ec"
        muted = "#8b92a2"
        subtle = "#5c6475"
        accent = "#5b8def"
        code_bg = "#0b0d11"
        pill_raw = "#64748b"
        pill_filt = "#5b8def"
        pill_proc = "#34d399"
    else:
        bg = "#fafafa"
        sidebar = "#f4f5f7"
        surface = "#ffffff"
        border = "#e4e7ec"
        text = "#111827"
        muted = "#64748b"
        subtle = "#94a3b8"
        accent = "#2563eb"
        code_bg = "#ffffff"
        pill_raw = "#64748b"
        pill_filt = "#2563eb"
        pill_proc = "#059669"

    st.markdown(
        f"""
        <style>
        /* Base typography & canvas */
        .stApp {{
            background-color: {bg};
            color: {text};
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        .block-container {{
            padding: 1.75rem 2.25rem 3rem 2.25rem;
            max-width: 1220px;
        }}

        /* Slim, calm sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {sidebar};
            border-right: 1px solid {border};
        }}
        section[data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.15rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: {border};
            margin: 0.85rem 0;
        }}

        /* Typography hierarchy */
        .tl-brand {{
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {text};
            line-height: 1.2;
        }}
        .tl-brand-sub {{
            font-size: 0.72rem;
            color: {muted};
            margin-top: 2px;
        }}
        .tl-section-label {{
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {subtle};
            margin: 0.25rem 0 0.35rem 0;
        }}
        .tl-step-kicker {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {accent};
            margin-bottom: 0.2rem;
        }}
        .tl-page-title {{
            font-size: 1.55rem;
            font-weight: 650;
            letter-spacing: -0.025em;
            color: {text};
            margin: 0;
            line-height: 1.25;
        }}
        .tl-page-desc {{
            font-size: 0.88rem;
            color: {muted};
            margin: 0.3rem 0 0 0;
            max-width: 72ch;
        }}
        .tl-divider {{
            height: 1px;
            background: {border};
            margin: 1rem 0 1.25rem 0;
        }}

        /* Active dataset lineage strip — hairline, no loud boxes */
        .tl-context-bar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.6rem;
            padding: 0.55rem 0.85rem;
            border: 1px solid {border};
            border-radius: 6px;
            background: {surface};
            margin-bottom: 1.25rem;
            font-size: 0.8rem;
            color: {muted};
        }}
        .tl-context-name {{
            color: {text};
            font-weight: 600;
        }}
        .tl-stage-tag {{
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            padding: 2px 7px;
            border-radius: 4px;
            border: 1px solid {border};
        }}
        .tl-stage-raw {{ color: {pill_raw}; border-color: {pill_raw}; }}
        .tl-stage-filtered {{ color: {pill_filt}; border-color: {pill_filt}; }}
        .tl-stage-processed {{ color: {pill_proc}; border-color: {pill_proc}; }}

        /* Subtle empty state */
        .tl-empty {{
            border: 1px dashed {border};
            border-radius: 8px;
            padding: 2.25rem 1.5rem;
            text-align: center;
            color: {muted};
            margin: 1rem 0;
        }}
        .tl-empty-title {{
            font-size: 0.96rem;
            font-weight: 600;
            color: {text};
            margin-bottom: 0.35rem;
        }}

        /* Clean monospace editor */
        div[data-testid="stTextArea"] textarea {{
            font-family: "JetBrains Mono", "Cascadia Code", "Fira Code", Consolas, monospace !important;
            font-size: 0.84rem !important;
            line-height: 1.55 !important;
            background-color: {code_bg} !important;
            color: {text} !important;
            border: 1px solid {border} !important;
            border-radius: 6px !important;
        }}

        /* Restrained metric styling */
        div[data-testid="stMetric"] {{
            padding: 0.35rem 0;
        }}
        div[data-testid="stMetricLabel"] p {{
            font-size: 0.74rem !important;
            color: {muted} !important;
        }}
        div[data-testid="stMetricValue"] {{
            font-size: 1.32rem !important;
            font-weight: 650 !important;
            letter-spacing: -0.02em;
        }}

        /* Tabs underline style */
        button[data-baseweb="tab"] {{
            font-size: 0.84rem !important;
            padding: 0.5rem 0.25rem !important;
            margin-right: 1.1rem !important;
        }}

        /* Subtle code blocks */
        pre {{
            border: 1px solid {border} !important;
            border-radius: 6px !important;
        }}

        /* Hide noisy Streamlit top decoration/footer */
        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}
        header[data-testid="stHeader"] {{
            background: transparent;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

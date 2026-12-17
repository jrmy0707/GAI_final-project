"""Local-only presentation helpers. No model, feature, or query state changes."""

from __future__ import annotations

from html import escape


def create_theme():
    import gradio as gr

    colors = {
        "body_background_fill": "#101516",
        "body_text_color": "#edf3ef",
        "body_text_color_subdued": "#a2b2ab",
        "background_fill_primary": "#192122",
        "background_fill_secondary": "#121a1b",
        "block_background_fill": "#192122",
        "block_border_color": "#303c3c",
        "block_label_background_fill": "transparent",
        "block_label_text_color": "#b8c8bf",
        "block_title_text_color": "#edf3ef",
        "block_info_text_color": "#98aaa0",
        "border_color_primary": "#303c3c",
        "border_color_accent": "#a9e8c0",
        "border_color_accent_subdued": "#41634f",
        "color_accent_soft": "#253e30",
        "input_background_fill": "#121a1b",
        "input_background_fill_focus": "#172221",
        "input_background_fill_hover": "#172221",
        "input_border_color": "#344340",
        "input_border_color_focus": "#a9e8c0",
        "input_border_color_hover": "#6b8f79",
        "input_placeholder_color": "#7f9388",
        "button_primary_background_fill": "#b7efce",
        "button_primary_background_fill_hover": "#d2f9df",
        "button_primary_border_color": "#b7efce",
        "button_primary_border_color_hover": "#d2f9df",
        "button_primary_text_color": "#13261b",
        "button_primary_text_color_hover": "#13261b",
        "button_secondary_background_fill": "#24322d",
        "button_secondary_background_fill_hover": "#30463a",
        "button_secondary_border_color": "#40574a",
        "button_secondary_border_color_hover": "#8bb79c",
        "button_secondary_text_color": "#dceee2",
        "button_secondary_text_color_hover": "#ffffff",
        "slider_color": "#b7efce",
        "loader_color": "#b7efce",
        "accordion_text_color": "#c9d8ce",
        "link_text_color": "#b7efce",
        "link_text_color_hover": "#e0fbea",
        "panel_background_fill": "#192122",
        "panel_border_color": "#303c3c",
        "table_text_color": "#dce8e0",
        "table_border_color": "#344340",
        "table_even_background_fill": "#192122",
        "table_odd_background_fill": "#14201c",
        "table_row_focus": "#2b4234",
        "code_background_fill": "#101918",
    }
    return gr.themes.Base(
        primary_hue="emerald",
        secondary_hue="teal",
        neutral_hue="slate",
        radius_size="lg",
        font=["Segoe UI", "Microsoft JhengHei", "sans-serif"],
        font_mono=["Cascadia Code", "Consolas", "monospace"],
    ).set(
        **{key + suffix: value for key, value in colors.items() for suffix in ("", "_dark")},
        color_accent="#b7efce",
        block_radius="12px",
        block_padding="14px",
        block_label_text_size="12px",
        block_label_text_weight="500",
        input_radius="9px",
        button_large_radius="10px",
        button_large_text_weight="600",
        button_large_padding="13px 20px",
        button_transition="background 150ms ease, border-color 150ms ease",
        layout_gap="16px",
        container_radius="16px",
        shadow_drop="none",
    )


HERO = """
<header class="studio-header">
  <div class="studio-brand">
    <div class="studio-mark" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div>
    <div><p class="studio-kicker">MERT × CLAP / MUSIC DISCOVERY</p><h1>聲音探索室</h1></div>
  </div>
  <div class="studio-tagline">從一段旋律，找到下一首。<span>音樂相似度檢索與文字歌單</span></div>
  <span class="studio-local"><i></i>本機音樂資料庫</span>
</header>
"""


def backend_heading(kind, count, device, extra=""):
    mert = kind == "MERT"
    title = "找到相似的聲音" if mert else "讓音樂遇見你的想像"
    description = (
        "選一段喜歡的音樂，探索資料庫中的相似歌曲。"
        if mert
        else "加入音色、節奏或氛圍描述，搭配參考音樂產生歌單。"
    )
    return (
        '<div class="backend-heading"><div>'
        f'<span class="backend-tag">{kind}</span><h2>{title}</h2><p>{description}</p></div>'
        '<div class="library-stats">'
        f"<span><strong>{count:,}</strong> 首候選</span><span>{escape(device.upper())}</span>"
        + (f"<span>{escape(extra)}</span>" if extra else "")
        + "</div></div>"
    )


def section_heading(number, title, description=""):
    return (
        '<div class="section-heading">'
        f"<span>{escape(number)}</span><div><h3>{escape(title)}</h3>"
        + (f"<p>{escape(description)}</p>" if description else "")
        + "</div></div>"
    )


def empty_results(playlist=False):
    return (
        '<div class="empty-state"><div class="empty-record" aria-hidden="true">'
        '<span></span></div><p class="empty-kicker">READY WHEN YOU ARE</p>'
        f"<h3>{'你的歌單，從一段音樂開始' if playlist else '下一首喜歡的歌，等你發現'}</h3>"
        f"<p>{'加入參考音樂與文字描述，再按「產生歌單」。' if playlist else '上傳音樂、選好片段，再按「分析／搜尋」。'}</p>"
        "</div>"
    )


def track_card(row, *, playlist=False):
    score = row["fusion_score"] if playlist else row["score"]
    genre = row.get("genre_top", "")
    return (
        '<div class="track-card">'
        f'<span class="track-rank" aria-label="第 {row["rank"]} 名">{row["rank"]:02d}</span>'
        '<div class="track-details">'
        f"<h3>{escape(str(row['title']))}</h3><p>{escape(str(row['artist']))}</p>"
        f'<div class="track-meta"><span>TRACK {row["track_id"]}</span>'
        + (f"<span>{escape(str(genre))}</span>" if genre else "")
        + '</div></div><div class="track-score">'
        f"<strong>{score:.4f}</strong><span>{'融合分數' if playlist else 'cosine 相似度'}</span>"
        "</div></div>"
    )


CSS = """
.gradio-container {
    width: 100% !important; max-width: 1440px !important; margin: 0 auto !important;
    padding: 30px 38px 20px !important; color-scheme: dark;
}
.gradio-container main.app { width: 100% !important; max-width: none !important; padding: 0 !important; }
.gradio-container footer { display: none !important; }
.gradio-container .studio-header {
    display: flex; align-items: center; justify-content: space-between;
    gap: 28px; padding: 8px 0 30px; border-bottom: 1px solid #303c3c;
}
.studio-brand { display: flex; align-items: center; gap: 17px; }
.studio-kicker { color: #91b5a0; font-size: 10px; letter-spacing: .16em; margin: 0 0 6px; }
.studio-brand h1 { color: #eff7f1; font-size: 29px; font-weight: 650; letter-spacing: .08em; line-height: 1.3; margin: 0; white-space: nowrap; }
.studio-mark { width: 48px; height: 48px; display: flex; align-items: center; justify-content: center; gap: 4px; border-radius: 13px; background: #b7efce; flex: none; }
.studio-mark i { display: block; width: 3px; background: #203d2b; border-radius: 4px; height: 15px; }
.studio-mark i:nth-child(2), .studio-mark i:nth-child(4) { height: 25px; }
.studio-mark i:nth-child(3) { height: 34px; }
.studio-tagline { font-size: 16px; color: #d3e1d8; line-height: 1.6; }
.studio-tagline span { display: block; color: #879d90; font-size: 12px; letter-spacing: .06em; }
.studio-local { display: inline-flex; align-items: center; gap: 8px; border: 1px solid #3a5143; color: #b5cbbb; padding: 8px 13px; border-radius: 30px; font-size: 11px; white-space: nowrap; }
.studio-local i { width: 6px; height: 6px; background: #b7efce; border-radius: 50%; box-shadow: 0 0 0 4px #233e2e; }
#discovery-tabs { border: none; margin-top: 4px; }
#discovery-tabs > .tab-wrapper { height: auto !important; min-height: 62px; }
#discovery-tabs [role="tablist"] { height: auto !important; min-height: 58px; gap: 8px; padding: 0 0 12px; border-bottom: 1px solid #303c3c; }
#discovery-tabs [role="tablist"] button { display: inline-flex; align-items: center; justify-content: center; height: auto !important; min-height: 44px; line-height: 1.5; padding: 11px 23px; border: 1px solid transparent; border-radius: 9px; color: #a3b7aa; background: transparent; font-size: 14px; }
#discovery-tabs [role="tablist"] button.selected { color: #c8f3d7; background: #243a2e; border-color: #47634f; box-shadow: none; }
#discovery-tabs [role="tablist"] button:hover { background: #203029; color: #e1f6e8; }
#discovery-tabs > .tabitem { border: none; padding: 4px 0 0; }
.backend-heading { display: flex; align-items: center; justify-content: space-between; gap: 20px; padding: 18px 0 10px; }
.backend-heading h2 { display: inline; margin: 0; font-size: 23px; font-weight: 550; color: #edf3ef; letter-spacing: .025em; }
.backend-heading p { color: #9ab0a2; font-size: 13px; line-height: 1.7; margin: 9px 0 0; }
.backend-tag { display: inline-block; vertical-align: 3px; color: #b7efce; border: 1px solid #47634f; font-size: 10px; letter-spacing: .09em; padding: 4px 7px; margin-right: 12px; border-radius: 5px; }
.library-stats { display: flex; align-items: center; gap: 0; font-size: 11px; color: #a3bbab; white-space: nowrap; }
.library-stats > span { padding: 0 14px; border-left: 1px solid #35463c; }
.library-stats > span:first-child { border: none; }
.library-stats strong { color: #e7f3eb; font-size: 21px; font-weight: 500; margin-right: 4px; font-variant-numeric: tabular-nums; }
.studio-workspace { gap: 24px !important; align-items: flex-start !important; }
.studio-workspace > .input-column { flex-basis: 0 !important; }
.studio-panel { padding: 22px !important; border: 1px solid #303f3a !important; border-radius: 16px !important; background: #192122 !important; gap: 17px !important; box-shadow: 0 8px 24px #0000000c; }
.studio-panel > .styler { background: transparent !important; gap: 16px !important; }
.studio-panel > .styler > button { border-radius: 10px !important; min-height: 40px; }
.studio-panel .form { background: transparent !important; }
.section-heading { display: flex; align-items: flex-start; gap: 11px; padding: 0 0 2px; }
.section-heading > span { color: #89bd9d; font-size: 11px; font-weight: 600; font-variant-numeric: tabular-nums; padding-top: 3px; letter-spacing: .06em; }
.section-heading h3 { font-size: 16px; font-weight: 550; color: #edf3ef; margin: 0; line-height: 1.5; }
.section-heading p { font-size: 12px; line-height: 1.7; color: #8fa798; margin: 4px 0 0; }
.studio-upload { border: 1px dashed #5c7c66 !important; background: #15241c !important; min-height: 142px; }
.studio-upload:hover { border-color: #b7efce !important; background: #1d3024 !important; }
.studio-upload .upload-container { min-height: 115px !important; }
.studio-upload button { color: #b9d3c2 !important; }
.studio-meta { border: none !important; background: transparent !important; padding: 0 !important; }
.studio-meta textarea { font-size: 11px !important; line-height: 1.65 !important; color: #a9bcb0 !important; background: #121b18 !important; }
.studio-meta label span { color: #8da597 !important; font-size: 11px !important; }
.studio-accordion { border-color: #34443d !important; border-radius: 10px !important; background: #15201c !important; }
.studio-accordion > .label-wrap { padding: 12px 14px !important; font-size: 12px !important; }
.studio-audio { min-width: 0 !important; }
.studio-audio .empty { min-height: 56px !important; }
.studio-status { border-left: 2px solid #99cfae !important; border-radius: 0 9px 9px 0 !important; background: #1b3024 !important; }
.studio-status textarea { color: #d4ebdb !important; background: transparent !important; font-size: 12px !important; line-height: 1.7 !important; }
.studio-status label span { color: #a6cab1 !important; }
.studio-hint { color: #96ad9e; font-size: 11px; line-height: 1.8; margin: 0; }
.studio-hint strong { color: #c9dfd0; font-weight: 500; }
.studio-primary { min-height: 48px !important; letter-spacing: .04em; }
.studio-prepare { align-self: end; min-height: 42px !important; margin-bottom: 2px; }
.studio-export { margin-top: 7px; }
.export-files:not(:has(a)) { display: none !important; }
.result-card { border: 1px solid #34443d !important; background: #17221c !important; border-radius: 13px !important; overflow: hidden; transition: border-color 160ms ease; }
.result-card:hover { border-color: #6b9279 !important; }
.result-card:has(.track-rank:first-child[aria-label="第 1 名"]) { border-color: #658d72 !important; }
.result-card > .styler { padding: 0 !important; background: transparent !important; gap: 0 !important; }
.result-card .track-label { padding: 0 !important; background: transparent !important; border: none !important; }
.result-card .studio-audio { border: none !important; background: transparent !important; padding: 0 15px 13px !important; }
.result-card .studio-audio > label { display: none !important; }
.track-card { display: flex; gap: 14px; align-items: flex-start; padding: 18px 18px 10px; }
.track-rank { display: grid; place-items: center; width: 36px; height: 36px; flex: none; border-radius: 9px; background: #273c2f; color: #b8e6c7; font-size: 15px; font-weight: 500; font-variant-numeric: tabular-nums; }
.track-details { min-width: 0; flex: 1; }
.track-details h3 { font-size: 15px; color: #edf5ef; font-weight: 600; line-height: 1.55; margin: 0 0 3px; overflow-wrap: anywhere; }
.track-details p { color: #a7c0af; font-size: 12px; line-height: 1.6; margin: 0; }
.track-meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 7px; color: #839f8e; font-size: 9px; letter-spacing: .05em; }
.track-meta span + span { padding-left: 9px; border-left: 1px solid #3b5142; }
.track-score { flex: none; text-align: right; padding-top: 2px; }
.track-score strong { display: block; color: #c7f1d5; font-size: 20px; line-height: 1.3; font-weight: 500; font-variant-numeric: tabular-nums; letter-spacing: -.02em; }
.track-score span { display: block; color: #88aa95; font-size: 9px; margin-top: 6px; }
#mert-results .result-card:not(:has(.track-card)) { display: none !important; }
.results-column:has(.track-card) .empty-state-wrap { display: none !important; }
.empty-state { display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; min-height: 285px; padding: 26px 18px 40px; border: 1px dashed #3a5042; border-radius: 13px; background: #14201a; }
.empty-record { width: 76px; height: 76px; border-radius: 50%; background: repeating-radial-gradient(circle, #243c2b 0px, #243c2b 1px, #17291e 2px, #17291e 6px); border: 1px solid #52735c; display: grid; place-items: center; margin: 0 0 20px; transform: rotate(-18deg); }
.empty-record span { width: 24px; height: 24px; border-radius: 50%; border: 8px solid #9bc4a6; background: #14201a; }
.empty-state .empty-kicker { color: #719d80; font-size: 9px; letter-spacing: .19em; margin: 0 0 11px; }
.empty-state h3 { color: #c4dbcc; font-size: 17px; font-weight: 500; margin: 0 0 10px; }
.empty-state p { color: #91ad9c; font-size: 12px; line-height: 1.7; margin: 0; }
.studio-footer { display: flex; justify-content: space-between; gap: 20px; padding: 23px 0 4px; border-top: 1px solid #303c3c; color: #718f7d; font-size: 10px; letter-spacing: .04em; }
.studio-footer b { color: #a8c7b3; font-weight: 500; }
.gradio-container button:focus-visible, .gradio-container [role="tab"]:focus-visible { outline: 2px solid #c0f5d3 !important; outline-offset: 3px; }
"""

# Keep media queries out of Gradio's selector rewriting. Use an explicit local
# scope so these rules also beat the base stylesheet at narrower viewports.
RESPONSIVE_CSS = """
@media (min-width: 1100px) { .gradio-container .studio-workspace > .input-column { position: sticky; top: 20px; } }
@media (max-width: 1099px) {
    .gradio-container.gradio-container { padding: 22px 24px !important; }
    .gradio-container .studio-tagline { display: none; }
    .gradio-container .library-stats > span { padding: 0 8px; }
}
@media (max-width: 760px) {
    .gradio-container.gradio-container { padding: 14px !important; }
    .gradio-container.gradio-container .studio-header { gap: 12px; padding-bottom: 22px; }
    .gradio-container .studio-brand { gap: 10px; }
    .gradio-container .studio-brand h1 { font-size: 23px !important; }
    .gradio-container .studio-mark { width: 40px; height: 44px; }
    .gradio-container .studio-kicker { font-size: 8px; letter-spacing: .08em; }
    .gradio-container .studio-local { font-size: 10px; padding: 7px 9px; }
    .gradio-container .backend-heading { align-items: flex-start; flex-direction: column; gap: 13px; padding-top: 12px; }
    .gradio-container .backend-heading h2 { font-size: 21px; }
    .gradio-container .library-stats > span:first-child { padding-left: 0; }
    .gradio-container .library-stats strong { font-size: 18px; }
    .gradio-container .studio-workspace { gap: 18px !important; }
    .gradio-container .studio-workspace > .input-column, .gradio-container .studio-workspace > .results-column { min-width: 0 !important; flex-basis: 100% !important; width: 100% !important; }
    .gradio-container .studio-panel { padding: 17px !important; }
    .gradio-container .playlist-options { flex-direction: column; }
    .gradio-container .playlist-options > * { width: 100% !important; min-width: 0 !important; flex-basis: auto !important; }
    .gradio-container #discovery-tabs [role="tablist"] { gap: 3px; }
    .gradio-container #discovery-tabs [role="tablist"] button { flex: 1; padding: 12px 8px; font-size: 12px; }
    .gradio-container .track-card { gap: 10px; padding: 15px 13px 9px; }
    .gradio-container .track-score strong { font-size: 18px; }
    .gradio-container .track-details h3 { font-size: 14px; }
    .gradio-container .studio-footer { flex-direction: column; gap: 6px; }
}
@media (prefers-reduced-motion: reduce) {
    .gradio-container *, .gradio-container *::before, .gradio-container *::after { transition: none !important; animation: none !important; }
}
"""

from __future__ import annotations

from .common import RetrievalError
from .extension_config import extension_path
from .ui_mert import UiController as UiController
from .ui_mert import build_mert_tab
from .ui_style import CSS, HERO, RESPONSIVE_CSS, create_theme


def create_app(config, index=None):
    import gradio as gr

    from .clap_query import ClapQueryService
    from .ui_clap import build_clap_tab

    mert_controller = clap_controller = None
    with gr.Blocks(
        title="聲音探索室 · MERT × CLAP",
        analytics_enabled=False,
        theme=create_theme(),
        # Gradio 5 rewrites nested @media selectors in `css`; keep these local
        # presentation rules intact so responsive layouts work in a standalone app.
        css=CSS,
        head=f"<style>{RESPONSIVE_CSS}</style>",
    ) as app:
        gr.HTML(HERO)
        with gr.Tabs(selected=config.data["ui"]["default_tab"], elem_id="discovery-tabs"):
            with gr.Tab("相似歌曲搜尋", id="mert_search"):
                try:
                    mert_controller = build_mert_tab(config, index)
                except (RetrievalError, OSError, ValueError, ImportError) as error:
                    gr.Markdown("## MERT 目前不可用\n" + str(error))
                    gr.Markdown(
                        "請檢查原設定與索引，或執行 `build-index --backend mert --limit 20`。CLAP 分頁可獨立使用。"
                    )
            with gr.Tab("歌曲與文字產生歌單", id="clap_playlist"):
                try:
                    if not config.data["clap"]["enabled"]:
                        raise RetrievalError(
                            "CLAP 尚未設定／啟用，請在設定檔加入 clap.enabled: true"
                        )
                    clap_controller = build_clap_tab(ClapQueryService(config))
                except (RetrievalError, OSError, ValueError, ImportError) as error:
                    gr.Markdown("## CLAP 歌單目前不可用\n" + str(error))
                    gr.Markdown(
                        "準備模型與獨立索引後即可在此分頁使用；MERT 分頁可獨立使用。\n\n"
                        "`prepare-model --backend clap` → `build-index --backend clap --limit 20`。\n\n"
                        "中文功能另執行 `prepare-model --backend translator`；英文與手動英文不要求翻譯模型。"
                    )
        gr.HTML(
            '<div class="studio-footer"><span><b>MERT × CLAP</b> / 聲音探索室</span>'
            "<span>FMA 音樂片段 · 本機推論 · 兩個分頁各自保存輸入與結果</span></div>"
        )
    app.queue(default_concurrency_limit=1)
    app.retrieval_controller = mert_controller
    app.clap_controller = clap_controller
    return app


def launch(config, index=None, **kwargs):
    app = create_app(config, index)
    allowed = [
        config.path("query_cache") / "previews",
        config.path("query_cache") / "candidates",
        config.path("evaluation_dir"),
        extension_path(config, "clap", "audio_cache") / "previews",
        extension_path(config, "clap", "audio_cache") / "candidates",
    ]
    for path in allowed:
        path.mkdir(parents=True, exist_ok=True)
    return app.launch(
        server_name=config.data["ui"]["host"],
        server_port=config.data["ui"]["port"],
        share=False,
        allowed_paths=[str(p) for p in allowed],
        show_error=True,
        inbrowser=False,
        ssr_mode=False,
        **kwargs,
    )

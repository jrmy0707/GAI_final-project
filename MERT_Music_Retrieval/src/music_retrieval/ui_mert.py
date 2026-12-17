from __future__ import annotations

import threading
import time
import uuid

import numpy as np
import pandas as pd

from .common import RetrievalError
from .evaluation import export_result
from .model import select_device
from .query import QueryService, QuerySession
from .ui_style import backend_heading, empty_results, section_heading, track_card


class UiController:
    """UI orchestration only; audio/features/ranking stay in shared modules."""

    def __init__(self, service):
        self.service = service
        self.sessions = {}
        self.mutex = threading.RLock()

    def session(self, token):
        with self.mutex:
            if token not in self.sessions:
                self.sessions[token] = QuerySession()
                self.sessions[token].layer = self.service.config.data["retrieval"]["default_layer"]
            return self.sessions[token]

    def delete(self, token):
        with self.mutex:
            self.sessions.pop(token, None)

    def analyze(self, token, progress=lambda *args, **kwargs: None):
        session = self.session(token)
        snapshot = session.snapshot()
        started = time.perf_counter()
        progress(0.1, desc="讀取特徵快取／執行 MERT（逐段）")
        vectors, hit = self.service.features(snapshot.source, snapshot.selection)
        progress(0.85, desc="同層精確搜尋")
        result = self.service.make_result(
            snapshot.source,
            snapshot.selection,
            vectors,
            snapshot.layer,
            query_id=snapshot.query_id,
            processing_seconds=time.perf_counter() - started,
            cache_hit=hit,
        )
        accepted = session.commit(snapshot, vectors, result)
        return {
            "generation": snapshot.generation,
            "query_id": snapshot.query_id,
            "accepted": accepted,
        }


def build_mert_tab(config, index=None):
    import gradio as gr

    service = QueryService(config, index)
    controller = UiController(service)
    device = select_device(config.model["device"])
    count = len(service.store.track_ids)
    limit = service.store.manifest["limit"]

    def blank():
        return [item for _ in range(5) for item in ("", None)] + [None]

    def range_text(selection):
        return (
            f"選段：{selection.start / 24000:.6f} → {selection.end / 24000:.6f} 秒；"
            f"實際 {selection.duration:.6f} 秒；24 kHz 樣本 [{selection.start}, {selection.end})"
        )

    def upload(path, token):
        session = controller.session(token)
        generation = session.invalidate()  # Immediately disarm old in-flight work.
        if not path:
            return [
                None,
                None,
                "尚未上傳",
                gr.update(value=0, interactive=False),
                gr.update(value=0, maximum=1, interactive=False),
                "",
                None,
                "請上傳音檔",
            ] + blank()
        try:
            source = service.upload(path)
            with session.mutex:
                if generation != session.generation:
                    return [gr.skip()] * 19
                session.invalidate(source)
                selection = session.selection
                installed_generation = session.generation
            maximum = max(0, (len(source.audio.waveform) - 720000) / 24000)
            indices = np.linspace(
                0, len(source.audio.waveform) - 1, min(2400, len(source.audio.waveform)), dtype=int
            )
            waveform = pd.DataFrame({"秒": indices / 24000, "振幅": source.audio.waveform[indices]})
            info = f"原檔：{source.path.name}｜實際長度 {source.audio.source_duration:.6f} 秒｜{source.audio.backend}"
            with session.mutex:
                if installed_generation != session.generation:
                    return [gr.skip()] * 19
            return [
                str(source.path),
                waveform,
                info,
                gr.update(value=0, minimum=0, maximum=maximum, interactive=maximum > 0),
                gr.update(value=0, maximum=max(maximum, 0.000001), interactive=maximum > 0),
                range_text(selection),
                None,
                "已讀取原檔；請選段並按分析／搜尋（尚未執行 MERT）",
            ] + blank()
        except (RetrievalError, OSError, ValueError) as e:
            with session.mutex:
                if generation != session.generation:
                    return [gr.skip()] * 19
            return [
                None,
                None,
                "音檔無法讀取",
                gr.update(value=0, interactive=False),
                gr.update(value=0, maximum=1, interactive=False),
                "",
                None,
                str(e),
            ] + blank()

    def start_changed(start, token, slider_event=False):
        session = controller.session(token)
        try:
            selection = session.change_start(float(start))
            sync = gr.update(value=selection.start / 24000)
            return [
                sync,
                range_text(selection),
                None,
                "選段已變更，請重新分析；切層不會重新推論",
            ] + blank()
        except (RetrievalError, TypeError, ValueError) as e:
            # Invalid input also invalidates earlier results, including export.
            with session.mutex:
                source = session.source
                session.invalidate(source)
                session.selection = None
            return [gr.update(value=0), "", None, str(e)] + blank()

    def preview(token):
        session = controller.session(token)
        try:
            snapshot = session.snapshot()
            path, selection = service.preview(snapshot.source, snapshot.selection.start / 24000)
            with session.mutex:
                if snapshot.generation != session.generation:
                    return gr.skip(), gr.skip()
            return str(path), range_text(selection)
        except (RetrievalError, OSError) as e:
            return None, str(e)

    def run_analysis(token, progress=gr.Progress()):
        session = controller.session(token)
        with session.mutex:
            generation = session.generation
        try:
            return controller.analyze(token, progress)
        except (RetrievalError, OSError, ValueError) as e:
            return {"generation": generation, "error": str(e)}

    def render(token, completed=None):
        session = controller.session(token)
        with session.mutex:
            generation = session.generation
            if completed and completed.get("generation") != generation:
                return [gr.skip()] * 12
            if completed and "error" in completed:
                return [completed["error"]] + blank()
            result = session.result
            if result is None:
                return ["請先按分析／搜尋"] + blank()
        outputs = []
        playback_errors = []
        for i in range(5):
            if i >= len(result["results"]):
                outputs.extend(["", None])
                continue
            row = result["results"][i]
            label = track_card(row)
            try:
                player = str(service.candidate_preview(row["track_id"]))
            except (RetrievalError, OSError) as e:
                player = None
                playback_errors.append(str(e))
            outputs.extend([label, player])
        with session.mutex:
            if generation != session.generation or result is not session.result:
                return [gr.skip()] * 12
        status = f"完成：layer {result['layer']}；查詢耗時 {result['processing_seconds']:.3f} 秒；特徵快取 {'命中' if result['feature_cache_hit'] else '未命中'}"
        if count < 5:
            status += f"。資料庫只有 {count} 首，候選不足 5 首。"
        if playback_errors:
            status += "。試聽錯誤：" + "；".join(playback_errors)
        return [status] + outputs + [None]

    def layer_changed(layer, token):
        session = controller.session(token)
        try:
            session.rerank(service, int(layer))
            return render(token)
        except RetrievalError as e:
            return [str(e)] + blank()

    def export(token):
        session = controller.session(token)
        try:
            with session.mutex:
                result = session.exportable(service.store.manifest["build_id"])
                path = (
                    config.path("evaluation_dir")
                    / f"{result['query_id']}_layer{result['layer']}_{uuid.uuid4().hex[:6]}.json"
                )
                paths = export_result(result, path)
            return [str(p) for p in paths], "已匯出 JSON、UTF-8 BOM CSV 與空白人工評分表"
        except (RetrievalError, OSError) as e:
            return None, str(e)

    token = gr.State(
        value=lambda: uuid.uuid4().hex, time_to_live=3600, delete_callback=controller.delete
    )
    completed = gr.State()
    gr.HTML(backend_heading("MERT", count, device, "音樂相似度"))
    with gr.Row(elem_classes="studio-workspace"):
        with gr.Column(scale=5, min_width=350, elem_classes="input-column"):
            with gr.Group(elem_classes="studio-panel"):
                gr.HTML(section_heading("01", "參考音樂", "上傳喜歡的聲音，作為探索的起點。"))
                file = gr.File(
                    label="上傳原始音檔（WAV／MP3／FLAC）",
                    file_types=[".wav", ".mp3", ".flac"],
                    type="filepath",
                    elem_classes="studio-upload",
                )
                info = gr.Textbox(
                    label="來源資訊", interactive=False, lines=2, elem_classes="studio-meta"
                )
                with gr.Accordion("原檔試聽與波形", open=False, elem_classes="studio-accordion"):
                    raw_player = gr.Audio(
                        label="原始音檔試聽",
                        interactive=False,
                        type="filepath",
                        elem_classes="studio-audio",
                    )
                    waveform = gr.LinePlot(
                        x="秒", y="振幅", label="波形預覽（僅顯示用取樣）", height=150
                    )
                gr.HTML(
                    section_heading("02", "選一段旋律", "連續擷取最多 30 秒；短檔使用完整音訊。")
                )
                with gr.Row():
                    start = gr.Number(
                        label="起點（秒）",
                        value=0,
                        precision=6,
                        interactive=False,
                        scale=1,
                        min_width=125,
                    )
                    slider = gr.Slider(
                        label="起點滑桿",
                        minimum=0,
                        maximum=1,
                        value=0,
                        step=0.01,
                        interactive=False,
                        scale=3,
                        min_width=150,
                    )
                selected = gr.Textbox(
                    label="實際選段範圍", interactive=False, lines=2, elem_classes="studio-meta"
                )
                preview_button = gr.Button("預覽選段（不執行 MERT）", size="sm")
                clip_player = gr.Audio(
                    label="實際選段試聽",
                    interactive=False,
                    type="filepath",
                    elem_classes="studio-audio",
                )
                layer = gr.Dropdown(
                    label="MERT hidden states 索引（12 為顯示預設，未評估最佳層）",
                    choices=list(range(13)),
                    value=config.data["retrieval"]["default_layer"],
                    type="value",
                )
                analyze = gr.Button("分析／搜尋", variant="primary", elem_classes="studio-primary")
                gr.HTML('<p class="studio-hint">分析完成後可直接切換層數，重新比較相似結果。</p>')
            with gr.Accordion("索引與特徵資訊", open=False, elem_classes="studio-accordion"):
                gr.Markdown(
                    f"範圍：{'全部 Small 候選' if limit is None else f'前 {limit} 個 Small 候選'}  \n"
                    f"索引：`{service.store.manifest['build_id']}`  \n"
                    "MERT · 24 kHz · 13 層特徵。索引更新後請重啟介面。"
                )
        with gr.Column(
            scale=7, min_width=380, elem_classes="results-column", elem_id="mert-results"
        ):
            with gr.Group(elem_classes="studio-panel"):
                gr.HTML(section_heading("03", "相似結果", "依同層 cosine 排序，點擊播放逐首比較。"))
                status = gr.Textbox(
                    label="進度／訊息",
                    value="請上傳音檔",
                    interactive=False,
                    lines=2,
                    elem_classes="studio-status",
                )
                gr.HTML(empty_results(), elem_classes="empty-state-wrap")
                cards = []
                for _ in range(5):
                    with gr.Group(elem_classes="result-card"):
                        cards.extend(
                            [
                                gr.HTML(elem_classes="track-label"),
                                gr.Audio(
                                    label="建庫相同範圍試聽",
                                    type="filepath",
                                    interactive=False,
                                    elem_classes="studio-audio",
                                ),
                            ]
                        )
                gr.HTML(
                    '<p class="studio-hint">相似度供試聽比較，分數不是機率。候選為 FMA 音樂片段。</p>'
                )
                export_button = gr.Button("匯出本次結果", elem_classes="studio-export")
                downloads = gr.File(
                    label="下載 JSON／CSV／人工評分表",
                    file_count="multiple",
                    interactive=False,
                    elem_classes="export-files",
                )
    result_outputs = [status, *cards, downloads]
    file.change(
        upload,
        [file, token],
        [raw_player, waveform, info, start, slider, selected, clip_player, *result_outputs],
        queue=False,
    )
    start.input(
        start_changed,
        [start, token],
        [slider, selected, clip_player, *result_outputs],
        queue=False,
    )
    slider.input(
        start_changed,
        [slider, token],
        [start, selected, clip_player, *result_outputs],
        queue=False,
    )
    preview_button.click(preview, [token], [clip_player, selected], queue=False)
    analyze.click(
        run_analysis, [token], [completed], concurrency_id="models", concurrency_limit=1
    ).then(render, [token, completed], result_outputs, queue=False)
    layer.input(layer_changed, [layer, token], result_outputs, queue=False)
    export_button.click(export, [token], [downloads, status], queue=False)
    return controller

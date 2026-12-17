from __future__ import annotations

import threading
import uuid

import numpy as np
import pandas as pd

from .clap_model import text_tokens
from .clap_query import ClapSession
from .common import RetrievalError
from .model import select_device
from .model_snapshots import lock_path
from .playlist_export import export_playlist
from .ui_style import backend_heading, empty_results, section_heading, track_card


class ClapUiController:
    def __init__(self, service):
        self.service = service
        self.sessions = {}
        self.jobs = {}
        self.mutex = threading.RLock()

    def session(self, token):
        with self.mutex:
            return self.sessions.setdefault(token, ClapSession(self.service.config))

    def delete(self, token):
        with self.mutex:
            self.sessions.pop(token, None)
            self.jobs = {k: v for k, v in self.jobs.items() if v[0] != token}

    def begin(self, token, kind="playlist"):
        session = self.session(token)
        with session.mutex:
            snapshot = (
                session.snapshot()
                if kind == "playlist"
                else (
                    session.text_revision,
                    session.english_revision,
                    session.original_text,
                    session.language,
                )
            )
        job = uuid.uuid4().hex
        with self.mutex:
            self.jobs[job] = (token, kind, snapshot)
        return job

    def work(self, token, job, progress=lambda *args, **kwargs: None):
        with self.mutex:
            stored = self.jobs.pop(job, None)
        if stored is None or stored[0] != token:
            raise RetrievalError("CLAP 工作已失效，請重新操作")
        _, kind, snapshot = stored
        session = self.session(token)
        if kind == "english":
            text_rev, english_rev, original, language = snapshot
            progress(0.1, desc="本機準備英文描述")
            prepared = self.service.translation.prepare_english(original, language)
            accepted = session.accept_english(text_rev, english_rev, prepared)
            return {
                "kind": kind,
                "text_revision": text_rev,
                "english_revision": session.english_revision if accepted else english_rev,
                "accepted": accepted,
            }
        with session.mutex:
            if snapshot.generation != session.generation:
                return {"generation": snapshot.generation, "accepted": False}
        progress(0.1, desc="準備實際使用的英文描述")
        prepared = snapshot.prepared or self.service.translation.prepare_english(
            snapshot.original_text, snapshot.language
        )
        if not session.accept_english(snapshot.text_revision, snapshot.english_revision, prepared):
            return {"generation": snapshot.generation, "accepted": False}
        with session.mutex:
            if snapshot.generation != session.generation:
                return {"generation": snapshot.generation, "accepted": False}
        progress(0.3, desc="CLAP 音訊／文字特徵及快取")
        analysis = self.service.analyze(snapshot, prepared)
        progress(0.9, desc="完整候選校準與歌單排序")
        accepted = session.commit(snapshot, analysis, self.service)
        return {
            "generation": snapshot.generation,
            "query_id": snapshot.query_id,
            "accepted": accepted,
        }


def build_clap_tab(service):
    import gradio as gr

    config = service.config
    controller = ClapUiController(service)
    p = config.data["playlist"]
    card_count = p["max_size"]

    def token_info(session):
        if session.prepared is None:
            return "尚未準備有效英文"
        try:
            _, count, maximum = text_tokens(
                config, service.lock, session.prepared.effective_english_text
            )
            return f"{count} / {maximum} tokens（包含 special tokens）；來源：{session.prepared.english_source}"
        except (RetrievalError, OSError, ValueError) as e:
            return str(e)

    def empty(session, message):
        english = session.prepared.effective_english_text if session.prepared else ""
        return [message, english, token_info(session), None, None] + [
            v for _ in range(card_count) for v in (gr.update(visible=False), "", None)
        ]

    def range_text(selection):
        return f"選段 {selection.start / 48000:.6f} → {selection.end / 48000:.6f} 秒；實際 {selection.duration:.6f} 秒；48 kHz 樣本 [{selection.start}, {selection.end})"

    def clap_upload(path, token):
        session = controller.session(token)
        generation = session.set_audio(None)
        if not path:
            return [
                None,
                None,
                "尚未上傳",
                gr.update(value=0, interactive=False),
                gr.update(value=0, maximum=1, interactive=False),
                "",
                None,
            ] + empty(session, "請上傳 CLAP 參考音樂")
        try:
            source = service.upload(path)
            with session.mutex:
                if generation != session.generation:
                    return [gr.skip()] * (12 + 3 * card_count)
                session.set_audio(source)
                installed = session.generation
                selection = session.selection
            maximum = max(0, (len(source.audio.waveform) - 1440000) / 48000)
            indices = np.linspace(
                0, len(source.audio.waveform) - 1, min(2400, len(source.audio.waveform)), dtype=int
            )
            waveform = pd.DataFrame({"秒": indices / 48000, "振幅": source.audio.waveform[indices]})
            with session.mutex:
                if installed != session.generation:
                    return [gr.skip()] * (12 + 3 * card_count)
            return [
                str(source.path),
                waveform,
                f"{source.path.name}｜實際長度 {source.audio.source_duration:.6f} 秒｜{source.audio.backend}",
                gr.update(value=0, minimum=0, maximum=maximum, interactive=maximum > 0),
                gr.update(value=0, maximum=max(maximum, 0.000001), interactive=maximum > 0),
                range_text(selection),
                None,
            ] + empty(session, "已讀取參考音樂，尚未執行 CLAP；請輸入需求後產生歌單")
        except (RetrievalError, OSError, ValueError) as e:
            with session.mutex:
                if generation != session.generation:
                    return [gr.skip()] * (12 + 3 * card_count)
            return [
                None,
                None,
                str(e),
                gr.update(value=0, interactive=False),
                gr.update(value=0, maximum=1, interactive=False),
                "",
                None,
            ] + empty(session, str(e))

    def clap_start_changed(value, token):
        session = controller.session(token)
        try:
            selection = session.change_start(float(value))
            return [gr.update(value=selection.start / 48000), range_text(selection), None] + empty(
                session, "選段已變更，請重新產生歌單；文字向量保留"
            )
        except (RetrievalError, ValueError, TypeError) as e:
            with session.mutex:
                session.invalidate()
                session.selection = None
                session.audio_vector = session.audio_scores = session.audio_key = None
            return [gr.update(value=0), "", None] + empty(session, str(e))

    def clap_preview(token):
        session = controller.session(token)
        try:
            with session.mutex:
                generation, source, selection = (
                    session.generation,
                    session.source,
                    session.selection,
                )
            if source is None or selection is None:
                raise RetrievalError("請先上傳並選取 CLAP 參考音樂")
            path, selected = service.preview(source, selection.start / 48000)
            with session.mutex:
                if generation != session.generation:
                    return gr.skip(), gr.skip()
            return str(path), range_text(selected)
        except (RetrievalError, OSError, ValueError) as e:
            return None, str(e)

    def clap_original_changed(text, language, token):
        session = controller.session(token)
        try:
            session.set_original(text, language)
            return empty(session, "原文或語言已更新；舊英文與歌單已失效，音訊向量保留")
        except RetrievalError as e:
            with session.mutex:
                session.invalidate()
                session.language = language
                session.text_revision += 1
                session.english_revision += 1
                session.prepared = session.text_vector = session.text_key = session.text_scores = (
                    None
                )
            return empty(session, str(e))

    def clap_english_changed(text, token):
        session = controller.session(token)
        session.set_english(text)
        return empty(session, "已採用手動英文；請重新產生歌單，音訊向量保留")

    def clap_begin(token):
        try:
            return controller.begin(token), "歌單工作已排程"
        except RetrievalError as e:
            return None, str(e)

    def clap_prepare_begin(token):
        return controller.begin(token, "english"), "正在準備英文描述"

    def clap_work(token, job, progress=gr.Progress()):
        session = controller.session(token)
        if not job:
            return {"generation": session.generation, "error": "請先上傳音檔並輸入需求"}
        with session.mutex:
            generation = session.generation
            text_revision, english_revision = session.text_revision, session.english_revision
        try:
            return controller.work(token, job, progress)
        except (RetrievalError, OSError, ValueError) as e:
            return {
                "generation": generation,
                "text_revision": text_revision,
                "english_revision": english_revision,
                "error": str(e),
            }

    def clap_render(token, completed=None):
        session = controller.session(token)
        with session.mutex:
            generation = session.generation
            if completed and (
                completed.get("generation") != generation or completed.get("accepted") is False
            ):
                return [gr.skip()] * (5 + 3 * card_count)
            if completed and "error" in completed:
                return empty(session, completed["error"])
            result = session.result
            if result is None:
                return empty(session, "請先產生歌單")
        rows = result["results"]
        columns = [
            "排名",
            "track ID",
            "曲名",
            "歌手",
            "音訊 cosine",
            "文字 cosine",
            "音訊 z-score",
            "文字 z-score",
            "融合分數",
        ]
        table = pd.DataFrame(
            [
                [
                    r["rank"],
                    r["track_id"],
                    r["title"],
                    r["artist"],
                    r["audio_score"],
                    r["text_score"],
                    r["audio_zscore"],
                    r["text_zscore"],
                    r["fusion_score"],
                ]
                for r in rows
            ],
            columns=columns,
        )
        cards = []
        errors = []
        for i in range(card_count):
            if i >= len(rows):
                cards.extend([gr.update(visible=False), "", None])
                continue
            r = rows[i]
            text = track_card(r, playlist=True)
            try:
                player = str(service.candidate_preview(r["track_id"]))
            except (RetrievalError, OSError) as e:
                player = None
                errors.append(str(e))
            cards.extend([gr.update(visible=True), text, player])
        with session.mutex:
            if generation != session.generation or result is not session.result:
                return [gr.skip()] * (5 + 3 * card_count)
            english = session.prepared.effective_english_text
            tokens = token_info(session)
        message = f"完成：實際回傳 {len(rows)} 首；文字影響 {result['text_weight']:.2f}；候選為 FMA 約 30 秒片段"
        if len(rows) < result["playlist_size_requested"]:
            message += "；有效候選不足，已回傳現有數量"
        degenerate = [
            kind for kind in ("audio", "text") if result["calibration"][kind]["degenerate"]
        ]
        if degenerate:
            message += "；無區辨分布：" + "、".join(degenerate) + "（標準化為 0，同分按 track ID）"
        if errors:
            message += "；試聽問題：" + "；".join(errors)
        return [message, english, tokens, table, None] + cards

    def clap_render_english(token, completed):
        session = controller.session(token)
        with session.mutex:
            if (
                not completed
                or completed.get("accepted") is False
                or completed.get("text_revision") != session.text_revision
                or completed.get("english_revision") != session.english_revision
            ):
                return [gr.skip()] * (5 + 3 * card_count)
            if "error" in completed:
                return empty(session, completed["error"])
            if session.result is None:
                return empty(session, "英文已準備，可修改後產生歌單")
            return clap_render(token)

    def clap_options_changed(weight, size, token):
        session = controller.session(token)
        try:
            if isinstance(size, bool) or float(size) != int(size):
                raise RetrievalError("歌單首數須為整數")
            session.rerank(service, float(weight), int(size))
            return clap_render(token)
        except (RetrievalError, TypeError, ValueError) as e:
            session.result = None
            return empty(session, str(e))

    def clap_export(token):
        session = controller.session(token)
        try:
            with session.mutex:
                result = session.exportable(service.store.manifest["build_id"])
                path = (
                    config.path("evaluation_dir")
                    / f"clap_{result['query_id']}_{uuid.uuid4().hex[:8]}.json"
                )
                paths = export_playlist(result, path)
            return [str(p) for p in paths], "已匯出 CLAP JSON、UTF-8 BOM CSV 與空白評分表"
        except (RetrievalError, OSError) as e:
            return None, str(e)

    token = gr.State(
        value=lambda: uuid.uuid4().hex, time_to_live=3600, delete_callback=controller.delete
    )
    job = gr.State()
    completed = gr.State()
    prepare_job = gr.State()
    prepared_result = gr.State()
    ready = config.data["translation"]["enabled"] and lock_path(config, "translator").is_file()
    gr.HTML(
        backend_heading(
            "CLAP",
            len(service.store.track_ids),
            select_device(config.data["clap"]["device"]),
            "中文翻譯就緒" if ready else "可用英文／手動英文",
        )
    )
    with gr.Row(elem_classes="studio-workspace"):
        with gr.Column(scale=5, min_width=350, elem_classes="input-column"):
            with gr.Group(elem_classes="studio-panel"):
                gr.HTML(section_heading("01", "參考音樂", "用一段音樂，保留你想延續的感覺。"))
                upload = gr.File(
                    label="CLAP 參考音樂（WAV／MP3／FLAC）",
                    file_types=[".wav", ".mp3", ".flac"],
                    type="filepath",
                    elem_classes="studio-upload",
                )
                info = gr.Textbox(
                    label="CLAP 原始音檔資訊",
                    interactive=False,
                    lines=2,
                    elem_classes="studio-meta",
                )
                with gr.Accordion(
                    "CLAP 原檔試聽與波形", open=False, elem_classes="studio-accordion"
                ):
                    raw_player = gr.Audio(
                        label="CLAP 原始音檔試聽",
                        type="filepath",
                        interactive=False,
                        elem_classes="studio-audio",
                    )
                    waveform = gr.LinePlot(
                        x="秒", y="振幅", label="CLAP 波形預覽（僅顯示用）", height=150
                    )
                gr.HTML(
                    section_heading("02", "選一段旋律", "連續擷取最多 30 秒；短檔使用完整音訊。")
                )
                with gr.Row():
                    start = gr.Number(
                        label="CLAP 起點（秒）",
                        value=0,
                        precision=6,
                        interactive=False,
                        scale=1,
                        min_width=125,
                    )
                    slider = gr.Slider(
                        label="CLAP 起點滑桿",
                        minimum=0,
                        maximum=1,
                        value=0,
                        step=0.01,
                        interactive=False,
                        scale=3,
                        min_width=150,
                    )
                selected = gr.Textbox(
                    label="CLAP 實際選段", interactive=False, lines=2, elem_classes="studio-meta"
                )
                preview = gr.Button("預覽 CLAP 選段", size="sm")
                clip = gr.Audio(
                    label="CLAP 選段試聽",
                    type="filepath",
                    interactive=False,
                    elem_classes="studio-audio",
                )
                gr.HTML(
                    '<p class="studio-hint">候選為 <strong>FMA 約 30 秒片段</strong>，供試聽比較，不代表整首商業歌曲。</p>'
                )
        with gr.Column(
            scale=7, min_width=380, elem_classes="results-column", elem_id="clap-results"
        ):
            with gr.Group(elem_classes="studio-panel"):
                gr.HTML(
                    section_heading(
                        "03", "描述你想聽的音樂", "中文或英文皆可，描述音色、節奏與氛圍。"
                    )
                )
                original = gr.Textbox(
                    label="文字需求（中文或英文）",
                    lines=3,
                    placeholder="例如：柔和電子音色、慢速節奏，適合夜晚放鬆",
                )
                with gr.Row():
                    language = gr.Dropdown(
                        label="語言模式",
                        choices=[("自動 auto", "auto"), ("中文 zh", "zh"), ("英文 en", "en")],
                        value=config.data["translation"]["default_language"],
                        scale=1,
                        min_width=140,
                    )
                    prepare = gr.Button(
                        "準備英文描述", size="sm", scale=1, elem_classes="studio-prepare"
                    )
                english = gr.Textbox(
                    label="實際使用的英文描述（可自行編輯）",
                    lines=2,
                    placeholder="產生歌單時會自動準備，也可先檢查並修改英文。",
                )
                tokens = gr.Textbox(
                    label="英文 token 長度／來源",
                    interactive=False,
                    lines=2,
                    elem_classes="studio-meta",
                )
                with gr.Row(elem_classes="playlist-options"):
                    weight = gr.Slider(
                        label="文字影響（0 音樂 → 1 文字）",
                        minimum=0,
                        maximum=1,
                        value=p["default_text_weight"],
                        step=p["text_weight_step"],
                        scale=3,
                        min_width=180,
                    )
                    size = gr.Number(
                        label="歌單首數",
                        value=p["default_size"],
                        precision=0,
                        minimum=p["min_size"],
                        maximum=p["max_size"],
                        scale=1,
                        min_width=90,
                    )
                generate = gr.Button("產生歌單", variant="primary", elem_classes="studio-primary")
                gr.HTML(
                    '<p class="studio-hint">分析後調整比例或首數即可直接重排。文字提供語意引導，不保證 BPM 或人聲硬性排除。</p>'
                )
            with gr.Group(elem_classes="studio-panel"):
                gr.HTML(
                    section_heading(
                        "04", "為你排列的歌單", "音樂與文字共同排序，從第一首開始探索。"
                    )
                )
                status = gr.Textbox(
                    label="CLAP 進度／訊息",
                    interactive=False,
                    value="請上傳音樂並輸入需求",
                    lines=2,
                    elem_classes="studio-status",
                )
                gr.HTML(empty_results(playlist=True), elem_classes="empty-state-wrap")
                with gr.Accordion(
                    "進階：原始分數與校準分數", open=False, elem_classes="studio-accordion"
                ):
                    gr.HTML(
                        '<p class="studio-hint">以全部候選校準兩組分數，再按文字影響加權。融合分數可為負，不是百分比或機率。</p>'
                    )
                    table = gr.Dataframe(interactive=False)
                cards = []
                for _ in range(card_count):
                    with gr.Group(visible=False, elem_classes="result-card") as group:
                        label = gr.HTML(elem_classes="track-label")
                        player = gr.Audio(
                            label="FMA 建庫相同範圍試聽",
                            type="filepath",
                            interactive=False,
                            elem_classes="studio-audio",
                        )
                    cards.extend([group, label, player])
                export = gr.Button("匯出歌單", elem_classes="studio-export")
                downloads = gr.File(
                    label="CLAP JSON／CSV／評分表",
                    file_count="multiple",
                    interactive=False,
                    elem_classes="export-files",
                )
    outputs = [status, english, tokens, table, downloads, *cards]
    upload.change(
        clap_upload,
        [upload, token],
        [raw_player, waveform, info, start, slider, selected, clip, *outputs],
        queue=False,
    )
    start.input(clap_start_changed, [start, token], [slider, selected, clip, *outputs], queue=False)
    slider.input(
        clap_start_changed, [slider, token], [start, selected, clip, *outputs], queue=False
    )
    preview.click(clap_preview, [token], [clip, selected], queue=False)
    original.input(clap_original_changed, [original, language, token], outputs, queue=False)
    language.input(clap_original_changed, [original, language, token], outputs, queue=False)
    english.input(clap_english_changed, [english, token], outputs, queue=False)
    prepare.click(clap_prepare_begin, [token], [prepare_job, status], queue=False).then(
        clap_work,
        [token, prepare_job],
        [prepared_result],
        concurrency_id="models",
        concurrency_limit=1,
    ).then(clap_render_english, [token, prepared_result], outputs, queue=False)
    generate.click(clap_begin, [token], [job, status], queue=False).then(
        clap_work, [token, job], [completed], concurrency_id="models", concurrency_limit=1
    ).then(clap_render, [token, completed], outputs, queue=False)
    weight.input(clap_options_changed, [weight, size, token], outputs, queue=False)
    size.input(clap_options_changed, [weight, size, token], outputs, queue=False)
    export.click(clap_export, [token], [downloads, status], queue=False)
    return controller

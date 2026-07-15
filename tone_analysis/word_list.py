from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from .word import WordPitch, _display_f0_range, _display_f0_values, _stable_f0_time_range


@dataclass
class WordPitchList:
    """A collection of WordPitch objects with batch operations."""

    words: list[WordPitch] = field(default_factory=list)
    name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __iter__(self):
        return iter(self.words)

    def __len__(self) -> int:
        return len(self.words)

    def __getitem__(
        self,
        item: int | slice | str | Iterable[int | slice | str],
    ) -> WordPitch | "WordPitchList":
        if isinstance(item, int):
            return self.words[item]
        if isinstance(item, slice):
            suffix = "_slice" if self.name else None
            return WordPitchList(
                words=[word.copy() for word in self.words[item]],
                name=f"{self.name}{suffix}" if suffix else None,
                metadata=self.metadata.copy(),
            )
        if isinstance(item, str):
            for word in self.words:
                if word.name == item:
                    return word
            raise KeyError(item)

        indices = self._indices_for_item(item)
        suffix = "_selection" if self.name else None
        return WordPitchList(
            words=[self.words[index].copy() for index in indices],
            name=f"{self.name}{suffix}" if suffix else None,
            metadata=self.metadata.copy(),
        )

    def __setitem__(self, item: int | str, word: WordPitch) -> None:
        self._validate_word(word)

        if isinstance(item, int):
            self.words[item] = word
            return

        if isinstance(item, str):
            if word.name != item:
                raise ValueError("word.name must match the key when assigning by name.")
            try:
                index = self._indices_for_item(item)[0]
            except KeyError:
                self.words.append(word)
            else:
                self.words[index] = word
            return

        raise TypeError("item must be an int or word name.")

    def __delitem__(self, item: int | slice | str | Iterable[int | slice | str]) -> None:
        self.remove(item)

    def __add__(self, other: "WordPitchList") -> "WordPitchList":
        if not isinstance(other, WordPitchList):
            return NotImplemented
        return WordPitchList.concat([self, other])

    def __radd__(self, other: Any) -> "WordPitchList":
        if other == 0:
            return self.copy()
        if not isinstance(other, WordPitchList):
            return NotImplemented
        return WordPitchList.concat([other, self])

    @classmethod
    def from_wav_folder(
        cls,
        folder: str | Path,
        *,
        pattern: str = "*.wav",
        recursive: bool = False,
        name: str | None = None,
        metadata_from_filename: Callable[[Path], dict[str, Any]] | None = None,
        **extract_kwargs: Any,
    ) -> "WordPitchList":
        folder = Path(folder)
        paths = sorted(folder.rglob(pattern) if recursive else folder.glob(pattern))
        words = []
        for path in paths:
            metadata = metadata_from_filename(path) if metadata_from_filename else {}
            words.append(
                WordPitch.from_wav(
                    path,
                    metadata=metadata,
                    **extract_kwargs,
                )
            )
        return cls(words=words, name=name or folder.name, metadata={"source_folder": str(folder)})

    def add(self, word: WordPitch) -> "WordPitchList":
        self._validate_word(word)
        self.words.append(word)
        return self

    def remove(self, item: int | slice | str | Iterable[int | slice | str]) -> "WordPitchList":
        indices = sorted(set(self._indices_for_item(item)), reverse=True)
        for index in indices:
            del self.words[index]
        return self

    def copy(self) -> "WordPitchList":
        return WordPitchList(
            words=[word.copy() for word in self.words],
            name=self.name,
            metadata=self.metadata.copy(),
        )

    @classmethod
    def concat(
        cls,
        lists: Iterable["WordPitchList"],
        *,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "WordPitchList":
        items = list(lists)
        words: list[WordPitch] = []
        sources = []

        for item in items:
            if not isinstance(item, WordPitchList):
                raise TypeError("concat() expects WordPitchList objects.")
            words.extend(word.copy() for word in item.words)
            sources.append(
                {
                    "name": item.name,
                    "metadata": item.metadata.copy(),
                    "count": len(item),
                }
            )

        if name is None:
            names = [item.name for item in items if item.name]
            name = "+".join(names) if names else None

        merged_metadata = {"sources": sources}
        if metadata is not None:
            merged_metadata.update(metadata)

        return cls(words=words, name=name, metadata=merged_metadata)

    def apply(self, func: Callable[[WordPitch], Any], *, copy: bool = False) -> "WordPitchList":
        target = self.copy() if copy else self
        for word in target.words:
            func(word)
        return target

    def extract_all(self, **kwargs: Any) -> "WordPitchList":
        return self.apply(lambda word: word.extract_f0(**kwargs))

    def trim_all(self, **kwargs: Any) -> "WordPitchList":
        return self.apply(lambda word: word.trim(**kwargs))

    def clean_all(self, **kwargs: Any) -> "WordPitchList":
        return self.apply(lambda word: word.clean_f0(**kwargs))

    def log_all(self, **kwargs: Any) -> "WordPitchList":
        return self.apply(lambda word: word.log_f0(**kwargs))

    def find_stable_all(self, **kwargs: Any) -> "WordPitchList":
        return self.apply(lambda word: word.find_stable(**kwargs))

    def z_normalize_all(self, **kwargs: Any) -> "WordPitchList":
        return self.apply(lambda word: word.z_normalize(**kwargs))

    def t_normalize_all(
        self,
        *,
        source_col: str = "stable_f0",
        target_col: str = "f0_t_norm",
    ) -> "WordPitchList":
        min_f0, max_f0 = self._global_min_max(source_col)
        for word in self.words:
            word.t_normalize(
                source_col=source_col,
                target_col=target_col,
                min_f0=min_f0,
                max_f0=max_f0,
            )
        return self

    def resample_all(self, **kwargs: Any) -> "WordPitchList":
        return self.apply(lambda word: word.resample(**kwargs))

    def set_tone(self, item: int | slice | str | Iterable[int | str], tone: Any) -> "WordPitchList":
        for index in self._indices_for_item(item):
            self.words[index].tone = tone
        return self

    def set_tones(self, tones: dict[int | str, Any]) -> "WordPitchList":
        for item, tone in tones.items():
            self.set_tone(item, tone)
        return self

    def tone_summary(self, *, missing_label: str = "unlabeled") -> pd.DataFrame:
        values = [word.tone if word.tone is not None else missing_label for word in self.words]
        if not values:
            return pd.DataFrame(columns=["tone", "count"])
        return (
            pd.Series(values, name="tone")
            .value_counts(dropna=False)
            .rename_axis("tone")
            .reset_index(name="count")
        )

    def export_tones(
        self,
        path: str | Path,
        *,
        missing_label: str = "",
        encoding: str = "utf-8-sig",
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "word_name": word.name,
                "tone": word.tone if word.tone is not None else missing_label,
            }
            for word in self.words
        ]
        pd.DataFrame(rows, columns=["word_name", "tone"]).to_csv(path, index=False, encoding=encoding)
        return path

    def annotate_tones_interactive(
        self,
        *,
        tones: Iterable[str] = ("T1", "T2", "T3", "T4"),
        column: str = "f0_t_norm",
        use_resampled: bool = False,
        height: int = 520,
        show_plot: bool = False,
        show: bool = True,
    ) -> "WordPitchListToneAnnotator":
        annotator = WordPitchListToneAnnotator(
            self,
            tones=list(tones),
            column=column,
            use_resampled=use_resampled,
            height=height,
            show_plot=show_plot,
        )
        if show:
            annotator.show()
        return annotator

    def edit_stable_f0_interactive(
        self,
        *,
        indices: int | slice | str | Iterable[int | str] | None = None,
        log_col: str = "f0_log",
        stable_col: str = "stable_f0",
        time_col: str = "time",
        height: int = 520,
        title: str | None = None,
        show_spectrogram: bool = True,
        spectrogram_mode: str = "overlay",
        spectrogram_kwargs: dict[str, Any] | None = None,
        show: bool = True,
    ) -> dict[str, Any]:
        """Review words one by one and manually save each stable F0 range.

        The returned dictionary exposes the same actions used by the notebook
        buttons, without introducing another public helper class.
        """
        selected_indices = (
            list(range(len(self.words)))
            if indices is None
            else self._indices_for_item(indices)
        )
        if not selected_indices:
            raise ValueError("No words were selected for stable F0 editing.")
        if spectrogram_mode not in {"overlay", "separate"}:
            raise ValueError("spectrogram_mode must be 'overlay' or 'separate'.")

        for word_index in selected_indices:
            word = self.words[word_index]
            word._require_data()
            word._require_column(log_col)
            word._require_column(time_col)

        current_position = 0
        start: float | None = None
        end: float | None = None
        pending_clicks: list[float] = []
        saved_indices: list[int] = []
        skipped_indices: list[int] = []
        finished = False
        preview_existing_stable = False
        figure: Any | None = None
        log_trace: Any | None = None
        stable_trace: Any | None = None
        spectrogram_trace: Any | None = None
        status: Any | None = None
        audio_output: Any | None = None
        widget: Any | None = None
        spectrogram_options = dict(spectrogram_kwargs or {})
        spectrogram_cache: dict[int, dict[str, Any] | None] = {}
        spectrogram_messages: dict[int, str] = {}
        state: dict[str, Any] = {}

        def current_index() -> int:
            return selected_indices[current_position]

        def current_word() -> WordPitch:
            return self.words[current_index()]

        def load_current_word() -> None:
            nonlocal start, end, pending_clicks, preview_existing_stable
            word = current_word()
            data = word._require_data()
            start, end = _stable_f0_time_range(
                data,
                stable_col=stable_col,
                time_col=time_col,
            )
            preview_existing_stable = stable_col in data.columns
            pending_clicks = []
            refresh()

        def stable_values_for_current(*, log_scale: bool = True) -> pd.Series:
            word = current_word()
            data = word._require_data()
            if preview_existing_stable and stable_col in data.columns:
                return _display_f0_values(data[stable_col], log_scale=log_scale)

            values = pd.Series(np.nan, index=data.index, dtype=float)
            if start is None or end is None:
                return values

            left = min(start, end)
            right = max(start, end)
            times = data[time_col].astype(float)
            selected = times.between(left, right, inclusive="both")
            values.loc[selected] = data.loc[selected, log_col].astype(float)
            return _display_f0_values(values, log_scale=log_scale)

        def spectrogram_for_current() -> dict[str, Any] | None:
            word_index = current_index()
            if word_index in spectrogram_cache:
                return spectrogram_cache[word_index]
            try:
                spectrogram = current_word().spectrogram(**spectrogram_options)
                spectrogram_cache[word_index] = spectrogram
                spectrogram_messages.pop(word_index, None)
                return spectrogram
            except (RuntimeError, ValueError) as exc:
                spectrogram_cache[word_index] = None
                spectrogram_messages[word_index] = str(exc)
                return None

        def select_range(new_start: float, new_end: float) -> dict[str, Any]:
            nonlocal start, end, pending_clicks, preview_existing_stable, finished
            left = float(new_start)
            right = float(new_end)
            if right < left:
                left, right = right, left
            start = left
            end = right
            pending_clicks = []
            preview_existing_stable = False
            finished = False
            refresh()
            return state

        def clear_selection() -> dict[str, Any]:
            nonlocal start, end, pending_clicks, preview_existing_stable, finished
            start = None
            end = None
            pending_clicks = []
            preview_existing_stable = False
            finished = False
            refresh()
            return state

        def save_current() -> dict[str, Any]:
            nonlocal preview_existing_stable, finished
            word = current_word()
            word.set_stable_f0_range(
                start,
                end,
                source_col=log_col,
                target_col=stable_col,
                time_col=time_col,
            )
            word_index = current_index()
            if word_index not in saved_indices:
                saved_indices.append(word_index)
            preview_existing_stable = True
            finished = False
            refresh()
            return state

        def go_next() -> dict[str, Any]:
            nonlocal current_position, finished
            if current_position >= len(selected_indices) - 1:
                finished = True
                refresh_status()
                return state
            current_position += 1
            finished = False
            load_current_word()
            return state

        def save_next() -> dict[str, Any]:
            save_current()
            return go_next()

        def empty_next() -> dict[str, Any]:
            clear_selection()
            save_current()
            return go_next()

        def skip() -> dict[str, Any]:
            word_index = current_index()
            if word_index not in skipped_indices:
                skipped_indices.append(word_index)
            return go_next()

        def previous() -> dict[str, Any]:
            nonlocal current_position, finished
            if current_position > 0:
                current_position -= 1
                finished = False
                load_current_word()
            else:
                finished = False
                refresh_status()
            return state

        def reset_clicks() -> dict[str, Any]:
            nonlocal pending_clicks, finished
            pending_clicks = []
            finished = False
            refresh_status()
            return state

        def finish() -> dict[str, Any]:
            nonlocal finished
            finished = True
            refresh_status()
            return state

        def play_current() -> Any:
            try:
                if audio_output is None:
                    return current_word().play()
                with audio_output:
                    audio_output.clear_output()
                    return current_word().play()
            except (RuntimeError, ValueError) as exc:
                message = str(exc)
                if audio_output is not None:
                    with audio_output:
                        audio_output.clear_output()
                        print(message)
                return message

        def handle_click(trace: Any, points: Any, click_state: Any) -> None:
            nonlocal start, end, pending_clicks, preview_existing_stable, finished
            point_inds = getattr(points, "point_inds", None)
            if not point_inds:
                return

            data = current_word()._require_data()
            time_value = float(data[time_col].iloc[point_inds[0]])
            pending_clicks.append(time_value)
            if len(pending_clicks) == 1:
                start = time_value
                end = time_value
                preview_existing_stable = False
                finished = False
                refresh()
                return

            select_range(pending_clicks[0], pending_clicks[1])

        def refresh() -> None:
            if figure is not None and log_trace is not None and stable_trace is not None:
                word = current_word()
                data = word._require_data()
                use_overlay = show_spectrogram and spectrogram_mode == "overlay"
                with figure.batch_update():
                    log_trace.x = data[time_col]
                    log_trace.y = _display_f0_values(data[log_col], log_scale=not use_overlay)
                    stable_trace.x = data[time_col]
                    stable_trace.y = stable_values_for_current(log_scale=not use_overlay)
                    if use_overlay:
                        figure.layout.yaxis2.range = _display_f0_range(
                            data[log_col],
                            stable_values_for_current(log_scale=True),
                            log_scale=False,
                        )
                    if spectrogram_trace is not None:
                        spectrogram = spectrogram_for_current()
                        if spectrogram is None:
                            spectrogram_trace.x = []
                            spectrogram_trace.y = []
                            spectrogram_trace.z = []
                        else:
                            spectrogram_trace.x = spectrogram["time"]
                            spectrogram_trace.y = spectrogram["frequency"]
                            spectrogram_trace.z = spectrogram["power_db"]
                    figure.layout.title = current_title()
                    refresh_selection_shape()
            refresh_status()

        def refresh_selection_shape() -> None:
            if figure is None:
                return
            if start is None or end is None:
                figure.layout.shapes = ()
                return

            left = min(start, end)
            right = max(start, end)
            figure.layout.shapes = (
                {
                    "type": "rect",
                    "xref": "x",
                    "yref": "paper",
                    "x0": left,
                    "x1": right,
                    "y0": 0,
                    "y1": 1,
                    "fillcolor": "rgba(214, 39, 40, 0.16)",
                    "line": {"width": 0},
                    "layer": "below",
                },
            )

        def refresh_status() -> None:
            if status is None:
                return

            range_text = "empty selection"
            if start is not None and end is not None:
                range_text = f"{min(start, end):.6g} to {max(start, end):.6g}"
            prompt = " / choose end" if len(pending_clicks) == 1 else ""
            done_text = " / finished" if finished else ""
            spectrogram_text = ""
            if show_spectrogram:
                message = spectrogram_messages.get(current_index())
                if message:
                    spectrogram_text = f" / spectrogram: {escape(message)}"
            status.value = (
                f"{current_position + 1} / {len(selected_indices)} "
                f"(index {current_index()}): {escape(current_word().name)}"
                f" / range: {escape(range_text)}"
                f" / saved: {len(saved_indices)}"
                f" / skipped: {len(skipped_indices)}"
                f"{prompt}{done_text}{spectrogram_text}"
            )

        def current_title() -> str:
            base_title = title or self.name or "WordPitchList stable F0 editor"
            return f"{base_title}: {current_position + 1}/{len(selected_indices)} {current_word().name}"

        state.update(
            {
                "widget": None,
                "indices": selected_indices,
                "saved_indices": saved_indices,
                "skipped_indices": skipped_indices,
                "get_index": current_index,
                "get_position": lambda: current_position,
                "get_word": current_word,
                "get_range": lambda: (start, end),
                "is_finished": lambda: finished,
                "select": select_range,
                "clear": clear_selection,
                "save": save_current,
                "save_next": save_next,
                "empty_next": empty_next,
                "skip": skip,
                "previous": previous,
                "reset_clicks": reset_clicks,
                "finish": finish,
                "play": play_current,
            }
        )

        if show:
            try:
                import plotly.graph_objects as go
                from plotly.subplots import make_subplots
                import ipywidgets as widgets
                from IPython.display import display
            except ImportError as exc:
                raise RuntimeError(
                    "Stable F0 list editing requires plotly, ipywidgets, and IPython in a notebook."
                ) from exc

            if show_spectrogram and spectrogram_mode == "separate":
                figure = go.FigureWidget(
                    make_subplots(
                        rows=2,
                        cols=1,
                        shared_xaxes=True,
                        row_heights=[0.42, 0.58],
                        vertical_spacing=0.04,
                    )
                )
            else:
                figure = go.FigureWidget()

            use_overlay = show_spectrogram and spectrogram_mode == "overlay"
            use_separate = show_spectrogram and spectrogram_mode == "separate"
            log_scatter = go.Scatter(
                mode="lines+markers",
                name="f0" if use_overlay else "log f0",
                yaxis="y2" if use_overlay else None,
                line={"width": 2, "color": "#1f77b4"},
                marker={"size": 7, "color": "#1f77b4"},
                hovertemplate=(
                    f"{'f0' if use_overlay else 'log f0'}<br>"
                    f"{escape(time_col)}: %{{x:.6g}}<br>"
                    f"{'Hz' if use_overlay else escape(log_col)}: %{{y:.6g}}<extra></extra>"
                ),
            )
            if use_separate:
                figure.add_trace(log_scatter, row=1, col=1)
            else:
                figure.add_trace(log_scatter)
            log_trace = figure.data[-1]
            log_trace.on_click(handle_click)

            stable_scatter = go.Scatter(
                mode="lines+markers",
                name="stable f0" if use_overlay else "stable log f0",
                yaxis="y2" if use_overlay else None,
                line={"width": 4, "color": "#d62728"},
                marker={"size": 8, "color": "#d62728"},
                hovertemplate=(
                    f"stable f0<br>"
                    f"{escape(time_col)}: %{{x:.6g}}<br>"
                    f"{'Hz' if use_overlay else escape(stable_col)}: %{{y:.6g}}<extra></extra>"
                ),
            )
            if use_separate:
                figure.add_trace(stable_scatter, row=1, col=1)
            else:
                figure.add_trace(stable_scatter)
            stable_trace = figure.data[-1]

            if show_spectrogram:
                heatmap = go.Heatmap(
                    colorscale="Gray",
                    zmin=spectrogram_options.get("min_db", -80),
                    zmax=0,
                    showscale=False,
                    name="spectrogram",
                    hovertemplate=(
                        "spectrogram<br>"
                        "time: %{x:.6g}<br>"
                        "frequency: %{y:.6g} Hz<br>"
                        "dB: %{z:.6g}<extra></extra>"
                    ),
                )
                if use_separate:
                    figure.add_trace(heatmap, row=2, col=1)
                    spectrogram_trace = figure.data[-1]
                else:
                    figure.add_trace(heatmap)
                    figure.data = (figure.data[-1], *figure.data[:-1])
                    spectrogram_trace = figure.data[0]

            figure.update_layout(
                height=height,
                template="plotly_white",
                hovermode="closest",
            )
            if use_separate:
                figure.update_yaxes(title_text="log10 pitch", row=1, col=1)
                figure.update_yaxes(title_text="frequency (Hz)", row=2, col=1)
                figure.update_xaxes(title_text=time_col, row=2, col=1)
            elif use_overlay:
                figure.update_xaxes(title_text=time_col)
                figure.update_yaxes(title_text="spectrogram frequency (Hz)")
                figure.update_layout(
                    yaxis2={
                        "title": "f0 (Hz)",
                        "overlaying": "y",
                        "side": "right",
                        "range": _display_f0_range(
                            current_word()._require_data()[log_col],
                            stable_values_for_current(log_scale=True),
                            log_scale=False,
                        ),
                        "showgrid": False,
                    }
                )
            else:
                figure.update_xaxes(title_text=time_col)
                figure.update_yaxes(title_text="log10 pitch")

            save_next_button = widgets.Button(description="Save & next", button_style="success")
            empty_next_button = widgets.Button(description="Empty & next")
            skip_button = widgets.Button(description="Skip")
            play_button = widgets.Button(description="Play")
            previous_button = widgets.Button(description="Previous")
            reset_button = widgets.Button(description="Reset clicks")
            finish_button = widgets.Button(description="Finish", button_style="warning")
            status = widgets.HTML()
            audio_output = widgets.Output()

            save_next_button.on_click(lambda _: save_next())
            empty_next_button.on_click(lambda _: empty_next())
            skip_button.on_click(lambda _: skip())
            play_button.on_click(lambda _: play_current())
            previous_button.on_click(lambda _: previous())
            reset_button.on_click(lambda _: reset_clicks())
            finish_button.on_click(lambda _: finish())

            controls = widgets.HBox(
                [
                    save_next_button,
                    empty_next_button,
                    skip_button,
                    play_button,
                    previous_button,
                    reset_button,
                    finish_button,
                    status,
                ]
            )
            widget = widgets.VBox([controls, figure, audio_output])
            state["widget"] = widget

        load_current_word()
        if show:
            display(widget)
        return state

    def filter(self, **criteria: Any) -> "WordPitchList":
        selected = []
        for word in self.words:
            if _matches_all_filters(word, criteria):
                selected.append(word.copy())
        suffix = "_filtered" if self.name else None
        return WordPitchList(
            words=selected,
            name=f"{self.name}{suffix}" if suffix else None,
            metadata=self.metadata.copy(),
        )

    def where(self, predicate: Callable[[WordPitch], bool], *, name: str | None = None) -> "WordPitchList":
        return WordPitchList(
            words=[word.copy() for word in self.words if predicate(word)],
            name=name or self.name,
            metadata=self.metadata.copy(),
        )

    def group_by(self, key: str) -> dict[Any, "WordPitchList"]:
        groups: dict[Any, list[WordPitch]] = {}
        for word in self.words:
            groups.setdefault(word.metadata.get(key), []).append(word.copy())
        return {
            value: WordPitchList(words=items, name=f"{self.name}_{key}_{value}", metadata=self.metadata.copy())
            for value, items in groups.items()
        }

    def to_dataframe(
        self,
        *,
        include_metadata: bool = True,
        use_resampled: bool = False,
        resampled_only: bool = False,
    ) -> pd.DataFrame:
        frames = []
        for index, word in enumerate(self.words):
            if resampled_only:
                data = word.resampled
            else:
                data = word.resampled if use_resampled and word.resampled is not None else word.data
            if data is None:
                continue
            frame = data.copy()
            frame.insert(0, "word_index", index)
            frame.insert(1, "word_name", word.name)
            frame.insert(2, "wav_path", word.wav_path)
            frame.insert(3, "valid", word.valid)
            if include_metadata:
                for key, value in word.metadata.items():
                    if _is_scalar(value):
                        frame[key] = value
            frames.append(frame)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def mean_curve(
        self,
        *,
        column: str = "f0_norm",
        time_col: str | None = None,
        use_resampled: bool = True,
    ) -> pd.DataFrame:
        data = self.to_dataframe(include_metadata=False, use_resampled=use_resampled)
        if data.empty:
            return pd.DataFrame()
        time_col = time_col or ("time_norm" if "time_norm" in data.columns else "time")
        if column not in data.columns:
            raise ValueError(f"Column {column!r} is missing.")

        grouped = data.groupby(time_col, as_index=False)[column].agg(
            mean="mean",
            std="std",
            count="count",
        )
        grouped["se"] = grouped["std"] / np.sqrt(grouped["count"])
        return grouped

    def plot_all(
        self,
        *,
        column: str = "f0_t_norm",
        color_by: str | Callable[[WordPitch], Any] | None = "tone",
        color_map: dict[Any, str] | None = None,
        missing_label: str = "unlabeled",
        use_resampled: bool = False,
        alpha: float = 0.55,
        dim_alpha: float = 0.12,
        line_width: int = 3,
        highlight_width: int = 5,
        highlight_color: str = "red",
        mode: str = "lines",
        width: int | None = None,
        height: int = 620,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        trim_nan_edges: bool = True,
        play_audio: bool = True,
        show: bool = True,
    ) -> "WordPitchListInteractivePlot":
        plot = WordPitchListInteractivePlot(
            self,
            column=column,
            color_by=color_by,
            color_map=color_map,
            missing_label=missing_label,
            use_resampled=use_resampled,
            alpha=alpha,
            dim_alpha=dim_alpha,
            line_width=line_width,
            highlight_width=highlight_width,
            highlight_color=highlight_color,
            mode=mode,
            width=width,
            height=height,
            xlim=xlim,
            ylim=ylim,
            trim_nan_edges=trim_nan_edges,
            play_audio=play_audio,
        )
        if show:
            plot.show()
        return plot

    def plot_mean(
        self,
        *,
        column: str = "f0_norm",
        ax: Any | None = None,
        show: bool = True,
        label: str | None = None,
        error: str | None = "se",
        **plot_kwargs: Any,
    ) -> Any:
        curve = self.mean_curve(column=column)
        if curve.empty:
            raise ValueError("No data available for plotting.")
        x_col = "time_norm" if "time_norm" in curve.columns else "time"

        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots()

        ax.plot(curve[x_col], curve["mean"], label=label or self.name, **plot_kwargs)
        if error in {"se", "std"}:
            yerr = curve[error].fillna(0)
            ax.fill_between(
                curve[x_col],
                curve["mean"] - yerr,
                curve["mean"] + yerr,
                alpha=0.2,
            )
        ax.set_title(self.name or "Mean pitch curve")
        ax.set_xlabel(x_col)
        ax.set_ylabel(column)
        ax.legend()
        if show:
            import matplotlib.pyplot as plt

            plt.show()
        return ax

    @staticmethod
    def plot_compare(
        lists: Iterable["WordPitchList"],
        *,
        column: str = "f0_norm",
        show: bool = True,
        **plot_kwargs: Any,
    ) -> Any:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()
        for item in lists:
            item.plot_mean(column=column, ax=ax, show=False, label=item.name, **plot_kwargs)
        if show:
            plt.show()
        return ax

    def select_interactive(
        self,
        *,
        column: str = "f0_norm",
        use_resampled: bool = True,
        mode: str = "lines+markers",
        marker_size: int = 6,
        line_width: int = 2,
        alpha: float = 0.8,
        height: int = 600,
        title: str | None = None,
        show: bool = True,
    ) -> "WordPitchListSelection":
        """Interactively remove clicked curves in a notebook and keep the selection state."""
        selection = WordPitchListSelection(
            self,
            column=column,
            use_resampled=use_resampled,
            mode=mode,
            marker_size=marker_size,
            line_width=line_width,
            alpha=alpha,
            height=height,
            title=title,
        )
        if show:
            selection.show()
        return selection

    def save(
        self,
        folder: str | Path,
        *,
        overwrite: bool = False,
        as_subfolder: bool = True,
    ) -> Path:
        folder = Path(folder)
        target = self._resolve_save_folder(folder, as_subfolder=as_subfolder)
        target.mkdir(parents=True, exist_ok=True)

        existing_files = [target / "metadata.json", target / "pitch_data.csv", target / "resampled_data.csv"]
        if any(path.exists() for path in existing_files) and not overwrite:
            raise FileExistsError(
                f"{target} already contains saved WordPitchList files. "
                "Use overwrite=True or choose another folder."
            )

        list_metadata = {
            "name": self.name,
            "metadata": self.metadata,
            "storage_version": 2,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "words": [
                {
                    "name": word.name,
                    "wav_path": word.wav_path,
                    "metadata": word.metadata,
                    "valid": word.valid,
                    "has_data": word.data is not None,
                    "has_resampled": word.resampled is not None,
                }
                for word in self.words
            ],
        }

        (target / "metadata.json").write_text(
            json.dumps(list_metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.to_dataframe(include_metadata=False).to_csv(target / "pitch_data.csv", index=False)
        self.to_dataframe(include_metadata=False, resampled_only=True).to_csv(
            target / "resampled_data.csv",
            index=False,
        )
        return target

    @classmethod
    def load(cls, folder: str | Path, *, name: str | None = None) -> "WordPitchList":
        folder = cls._resolve_load_folder(Path(folder), name=name)
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        data_path = folder / "pitch_data.csv"
        resampled_path = folder / "resampled_data.csv"
        all_data = _read_csv_or_empty(data_path)
        all_resampled = _read_csv_or_empty(resampled_path)

        words = []
        for index, info in enumerate(metadata.get("words", [])):
            word_data = None
            if not all_data.empty:
                subset = all_data[all_data["word_index"] == index].copy()
                if not subset.empty:
                    word_data = subset.drop(
                        columns=["word_index", "word_name", "wav_path", "valid", "is_unreasonable"],
                        errors="ignore",
                    )
            resampled_data = None
            if not all_resampled.empty:
                subset = all_resampled[all_resampled["word_index"] == index].copy()
                if not subset.empty:
                    resampled_data = subset.drop(
                        columns=["word_index", "word_name", "wav_path", "valid", "is_unreasonable"],
                        errors="ignore",
                    )
            words.append(
                WordPitch(
                    name=info["name"],
                    wav_path=info.get("wav_path"),
                    data=word_data,
                    resampled=resampled_data,
                    metadata=info.get("metadata", {}),
                    valid=bool(info.get("valid", not bool(info.get("is_unreasonable", False)))),
                )
            )

        return cls(
            words=words,
            name=metadata.get("name"),
            metadata=metadata.get("metadata", {}),
        )

    def _resolve_save_folder(self, folder: Path, *, as_subfolder: bool) -> Path:
        if as_subfolder:
            return folder / _safe_folder_name(self.name or "word_pitch_list")
        return folder

    def _global_min_max(self, column: str) -> tuple[float, float]:
        values = []
        for word in self.words:
            if not word.valid:
                continue
            data = word._require_data()
            word._require_column(column)
            series = data[column].astype(float)
            finite_values = series[np.isfinite(series)]
            if not finite_values.empty:
                values.append(finite_values)

        if not values:
            raise ValueError(f"No finite values found in column {column!r}.")

        all_values = pd.concat(values, ignore_index=True)
        min_value = float(all_values.min())
        max_value = float(all_values.max())
        if max_value == min_value:
            raise ValueError(f"Column {column!r} has the same min and max value.")
        return min_value, max_value

    def _color_lookup(
        self,
        *,
        color_by: str | Callable[[WordPitch], Any] | None,
        color_map: dict[Any, str] | None,
        missing_label: str,
    ) -> Callable[[WordPitch], tuple[Any, str]] | None:
        if color_by is None:
            return None

        if callable(color_by):
            key_func = color_by
        else:
            key_func = lambda word: word.metadata.get(color_by)

        keys = []
        for word in self.words:
            key = key_func(word)
            keys.append(missing_label if _is_missing_scalar(key) else key)

        resolved_map = dict(color_map or {})
        missing_keys = [key for key in dict.fromkeys(keys) if key not in resolved_map]
        if missing_keys:
            import matplotlib.pyplot as plt
            from matplotlib.colors import to_hex

            color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
            for offset, key in enumerate(missing_keys):
                # Matplotlib palettes may contain RGB tuples or shorthand such as
                # ``C0``; Plotly requires a CSS-compatible color value.
                resolved_map[key] = to_hex(color_cycle[offset % len(color_cycle)])

        def lookup(word: WordPitch) -> tuple[Any, str]:
            key = key_func(word)
            key = missing_label if _is_missing_scalar(key) else key
            return key, resolved_map[key]

        return lookup

    @staticmethod
    def _validate_word(word: WordPitch) -> None:
        if not isinstance(word, WordPitch):
            raise TypeError("word must be a WordPitch object.")

    def _indices_for_item(self, item: int | slice | str | Iterable[int | str]) -> list[int]:
        if isinstance(item, int):
            self.words[item]
            return [item if item >= 0 else len(self.words) + item]

        if isinstance(item, slice):
            return list(range(len(self.words))[item])

        if isinstance(item, str):
            for index, word in enumerate(self.words):
                if word.name == item:
                    return [index]
            raise KeyError(item)

        try:
            indices = []
            for value in item:
                indices.extend(self._indices_for_item(value))
            return indices
        except TypeError as exc:
            raise TypeError("item must be an int, slice, word name, or iterable of ints/names.") from exc

    @classmethod
    def _resolve_load_folder(cls, folder: Path, *, name: str | None) -> Path:
        if _is_saved_word_list_folder(folder):
            return folder

        if name is not None:
            named_folder = folder / _safe_folder_name(name)
            if _is_saved_word_list_folder(named_folder):
                return named_folder
            raise FileNotFoundError(f"No saved WordPitchList named {name!r} was found in {folder}.")

        candidates = sorted(path for path in folder.iterdir() if path.is_dir() and _is_saved_word_list_folder(path))
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            raise FileNotFoundError(f"No saved WordPitchList was found in {folder}.")
        names = ", ".join(path.name for path in candidates)
        raise ValueError(f"{folder} contains multiple saved WordPitchLists: {names}. Pass name=... to choose one.")


class WordPitchListInteractivePlot:
    """Notebook helper for hover inspection and click-to-highlight pitch curves."""

    def __init__(
        self,
        word_list: WordPitchList,
        *,
        column: str,
        color_by: str | Callable[[WordPitch], Any] | None,
        color_map: dict[Any, str] | None,
        missing_label: str,
        use_resampled: bool,
        alpha: float,
        dim_alpha: float,
        line_width: int,
        highlight_width: int,
        highlight_color: str,
        mode: str,
        width: int | None,
        height: int,
        xlim: tuple[float, float] | None,
        ylim: tuple[float, float] | None,
        trim_nan_edges: bool,
        play_audio: bool,
    ) -> None:
        self.word_list = word_list
        self.column = column
        self.color_by = color_by
        self.color_map = color_map
        self.missing_label = missing_label
        self.use_resampled = use_resampled
        self.alpha = alpha
        self.dim_alpha = dim_alpha
        self.line_width = line_width
        self.highlight_width = highlight_width
        self.highlight_color = highlight_color
        self.mode = mode
        self.width = width
        self.height = height
        self.xlim = xlim
        self.ylim = ylim
        self.trim_nan_edges = trim_nan_edges
        self.play_audio = play_audio
        self.highlighted_index: int | None = None
        self._figure: Any | None = None
        self._status: Any | None = None
        self._audio_output: Any | None = None
        self._highlight_trace: Any | None = None
        self._traces_by_index: dict[int, Any] = {}
        self._base_colors: dict[int, str] = {}
        self._background_dimmed = False
        self._color_lookup = word_list._color_lookup(
            color_by=color_by,
            color_map=color_map,
            missing_label=missing_label,
        )

    @property
    def highlighted_word(self) -> WordPitch | None:
        if self.highlighted_index is None:
            return None
        return self.word_list[self.highlighted_index]

    def highlight(self, index: int) -> None:
        self._validate_index(index)
        self.highlighted_index = index
        self._refresh()

    def clear_highlight(self) -> None:
        self.highlighted_index = None
        self._refresh()

    def show(self) -> Any:
        try:
            import plotly.graph_objects as go
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError as exc:
            raise RuntimeError(
                "Interactive plotting requires plotly, ipywidgets, and IPython in a notebook."
            ) from exc

        self._figure = go.FigureWidget()
        self._highlight_trace = None
        self._traces_by_index = {}
        self._base_colors = {}
        self._background_dimmed = False

        for index, word in enumerate(self.word_list):
            plot_data = self._plot_data_for_word(word)
            if plot_data is None:
                continue
            data, x_col = plot_data
            color_key, color = self._color_for_word(word)
            self._base_colors[index] = color
            self._figure.add_trace(
                go.Scatter(
                    x=data[x_col],
                    y=data[self.column],
                    mode=self.mode,
                    name=f"{index}: {word.name}",
                    line={"width": self.line_width, "color": color},
                    marker={"size": 5, "color": color},
                    opacity=self.alpha,
                    customdata=self._customdata_for_word(word, index, color_key, len(data)),
                    hovertemplate=self._hovertemplate(x_col),
                )
            )
            trace = self._figure.data[-1]
            trace.on_click(self._make_click_handler(index))
            self._traces_by_index[index] = trace

        self._figure.add_trace(
            go.Scatter(
                x=[],
                y=[],
                mode=self.mode,
                name="highlight",
                line={"width": self.highlight_width, "color": self.highlight_color},
                marker={"size": 5, "color": self.highlight_color},
                opacity=1.0,
                visible=False,
                showlegend=False,
                hovertemplate=self._hovertemplate("time"),
            )
        )
        self._highlight_trace = self._figure.data[-1]

        self._figure.update_layout(
            title=self.word_list.name or "WordPitchList interactive plot",
            xaxis_title="time_norm or time",
            yaxis_title=self.column,
            width=self.width,
            height=self.height,
            template="plotly_white",
            hovermode="closest",
        )
        if self.xlim is not None:
            self._figure.update_xaxes(range=list(self.xlim))
        if self.ylim is not None:
            self._figure.update_yaxes(range=list(self.ylim))

        clear_button = widgets.Button(description="Clear highlight")
        play_button = widgets.Button(description="Play highlighted")
        self._status = widgets.HTML()
        self._audio_output = widgets.Output()
        clear_button.on_click(lambda _: self.clear_highlight())
        play_button.on_click(lambda _: self.play_highlighted())

        buttons = [clear_button]
        if self.play_audio:
            buttons.append(play_button)
        widget = widgets.VBox([widgets.HBox([*buttons, self._status]), self._figure, self._audio_output])
        self._refresh()
        display(widget)
        return widget

    def _plot_data_for_word(self, word: WordPitch) -> tuple[pd.DataFrame, str] | None:
        data = (
            word.resampled
            if self.use_resampled and word.resampled is not None and self.column in word.resampled.columns
            else word.data
        )
        if data is None or self.column not in data.columns:
            return None
        x_col = "time_norm" if "time_norm" in data.columns else "time"
        if x_col not in data.columns:
            return None
        if self.trim_nan_edges:
            data = self._trim_nan_edges_for_plot(data, x_col)
        return data, x_col

    def _trim_nan_edges_for_plot(self, data: pd.DataFrame, x_col: str) -> pd.DataFrame:
        valid = data[self.column].notna()
        if not valid.any():
            return data.iloc[0:0].copy()

        valid_positions = np.flatnonzero(valid.to_numpy())
        first_pos = int(valid_positions[0])
        last_pos = int(valid_positions[-1])
        trimmed = data.iloc[first_pos : last_pos + 1].copy()
        trimmed[x_col] = trimmed[x_col] - trimmed[x_col].iloc[0]
        return trimmed

    def _color_for_word(self, word: WordPitch) -> tuple[Any, str]:
        if self._color_lookup is None:
            return "", "#1f77b4"
        return self._color_lookup(word)

    def _customdata_for_word(self, word: WordPitch, index: int, color_key: Any, row_count: int) -> list[list[Any]]:
        metadata = ", ".join(
            f"{key}={value}"
            for key, value in word.metadata.items()
            if _is_scalar(value)
        )
        row = [
            index,
            word.name,
            word.wav_path or "",
            color_key,
            metadata,
        ]
        return [row] * row_count

    def _hovertemplate(self, x_col: str) -> str:
        return (
            "index: %{customdata[0]}<br>"
            "word: %{customdata[1]}<br>"
            "wav: %{customdata[2]}<br>"
            "group: %{customdata[3]}<br>"
            "metadata: %{customdata[4]}<br>"
            f"{x_col}: %{{x:.6g}}<br>"
            f"{self.column}: %{{y:.6g}}<extra></extra>"
        )

    def _make_click_handler(self, index: int) -> Callable[[Any, Any, Any], None]:
        def handle_click(trace: Any, points: Any, state: Any) -> None:
            if getattr(points, "point_inds", None):
                self.highlight(index)

        return handle_click

    def play_highlighted(self) -> Any:
        if self.highlighted_index is None:
            return self._show_audio_message("No highlighted word.")

        word = self.word_list[self.highlighted_index]
        if word.wav_path is None:
            return self._show_audio_message(f"{word.name!r} does not have a wav_path.")

        try:
            from IPython.display import Audio, display
        except ImportError as exc:
            raise RuntimeError("Audio playback is available in IPython/Jupyter.") from exc

        audio = Audio(filename=word.wav_path)
        if self._audio_output is None:
            display(audio)
        else:
            with self._audio_output:
                self._audio_output.clear_output()
                display(audio)
        return audio

    def _show_audio_message(self, message: str) -> str:
        if self._audio_output is not None:
            with self._audio_output:
                self._audio_output.clear_output()
                print(message)
        return message

    def _refresh(self) -> None:
        self._refresh_background_opacity()
        self._refresh_highlight_trace()

        if self._status is not None:
            if self.highlighted_index is None:
                self._status.value = "No highlighted line"
            else:
                word = self.word_list[self.highlighted_index]
                self._status.value = f"Highlighted: {self.highlighted_index}: {word.name}"

    def _refresh_background_opacity(self) -> None:
        should_dim = self.highlighted_index is not None
        if should_dim == self._background_dimmed:
            return

        opacity = self.dim_alpha if should_dim else self.alpha
        if self._figure is not None:
            with self._figure.batch_update():
                for trace in self._traces_by_index.values():
                    trace.opacity = opacity
        else:
            for trace in self._traces_by_index.values():
                trace.opacity = opacity
        self._background_dimmed = should_dim

    def _refresh_highlight_trace(self) -> None:
        if self._highlight_trace is None:
            return

        if self.highlighted_index is None:
            self._highlight_trace.visible = False
            return

        word = self.word_list[self.highlighted_index]
        plot_data = self._plot_data_for_word(word)
        if plot_data is None:
            self._highlight_trace.visible = False
            return

        data, x_col = plot_data
        color_key, _ = self._color_for_word(word)
        self._highlight_trace.x = data[x_col]
        self._highlight_trace.y = data[self.column]
        self._highlight_trace.customdata = self._customdata_for_word(
            word,
            self.highlighted_index,
            color_key,
            len(data),
        )
        self._highlight_trace.hovertemplate = self._hovertemplate(x_col)
        self._highlight_trace.visible = True

    def _validate_index(self, index: int) -> None:
        if index < 0 or index >= len(self.word_list):
            raise IndexError(index)


class WordPitchListToneAnnotator:
    """Notebook helper for assigning tone labels to multiple words at once."""

    _palette = (
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
    )

    def __init__(
        self,
        word_list: WordPitchList,
        *,
        tones: list[str],
        column: str,
        use_resampled: bool,
        height: int,
        show_plot: bool,
    ) -> None:
        self.word_list = word_list
        self.tones = tones
        self.column = column
        self.use_resampled = use_resampled
        self.height = height
        self.show_plot = show_plot
        self.selected_indices: list[int] = []
        self._selector: Any | None = None
        self._status: Any | None = None
        self._figure: Any | None = None
        self._traces_by_index: dict[int, Any] = {}

    @property
    def tone_map(self) -> dict[str, Any]:
        return {word.name: word.tone for word in self.word_list}

    def assign(self, tone: Any, items: int | slice | str | Iterable[int | str] | None = None) -> "WordPitchListToneAnnotator":
        target = self.selected_indices if items is None else items
        self.word_list.set_tone(target, tone)
        self._refresh()
        return self

    def clear(self, items: int | slice | str | Iterable[int | str] | None = None) -> "WordPitchListToneAnnotator":
        return self.assign(None, items=items)

    def select_unlabeled(self) -> list[int]:
        self.selected_indices = [index for index, word in enumerate(self.word_list) if word.tone is None]
        if self._selector is not None:
            self._selector.value = tuple(self.selected_indices)
        self._refresh()
        return self.selected_indices

    def to_list(self, *, name: str | None = None) -> WordPitchList:
        return WordPitchList(
            words=[word.copy() for word in self.word_list],
            name=name or _derived_name(self.word_list.name, "tone_annotated"),
            metadata={
                **self.word_list.metadata.copy(),
                "tone_annotation_source": self.word_list.name,
                "tone_annotation_column": self.column,
            },
        )

    def show(self) -> Any:
        try:
            import plotly.graph_objects as go
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError as exc:
            raise RuntimeError(
                "Tone annotation requires plotly, ipywidgets, and IPython in a notebook."
            ) from exc

        self._traces_by_index = {}
        if self.show_plot:
            self._figure = go.FigureWidget()
            for index, word in enumerate(self.word_list):
                plot_data = self._plot_data_for_word(word)
                if plot_data is None:
                    continue
                data, x_col = plot_data
                self._figure.add_trace(
                    go.Scatter(
                        x=data[x_col],
                        y=data[self.column],
                        mode="lines+markers",
                        name=f"{index}: {word.name}",
                        line={"width": 2, "color": self._tone_color(word.tone)},
                        marker={"size": 6, "color": self._tone_color(word.tone)},
                        opacity=0.45,
                        hovertemplate=(
                            f"{index}: {word.name}<br>"
                            f"tone: {word.tone if word.tone is not None else 'unlabeled'}<br>"
                            f"{x_col}: %{{x:.6g}}<br>"
                            f"{self.column}: %{{y:.6g}}<extra></extra>"
                        ),
                    )
                )
                self._traces_by_index[index] = self._figure.data[-1]

            self._figure.update_layout(
                title=self.word_list.name or "Tone annotation",
                xaxis_title="time_norm or time",
                yaxis_title=self.column,
                height=self.height,
                template="plotly_white",
                hovermode="closest",
            )

        self._selector = widgets.SelectMultiple(
            options=self._selector_options(),
            rows=min(max(len(self.word_list), 8), 24),
            layout=widgets.Layout(width="340px"),
        )
        tone_buttons = [self._make_tone_button(tone, widgets) for tone in self.tones]
        custom_tone = widgets.Text(description="Custom", placeholder="custom tone label")
        assign_custom_button = widgets.Button(description="Assign custom", button_style="success")
        clear_button = widgets.Button(description="Clear selected")
        unlabeled_button = widgets.Button(description="Select unlabeled")
        self._status = widgets.HTML()

        def on_selection_change(change: Any) -> None:
            self.selected_indices = list(change["new"])
            self._refresh_figure_style()

        def on_assign_custom(_: Any) -> None:
            tone = custom_tone.value.strip()
            if not tone:
                return
            self.assign(tone)

        self._selector.observe(on_selection_change, names="value")
        assign_custom_button.on_click(on_assign_custom)
        clear_button.on_click(lambda _: self.clear())
        unlabeled_button.on_click(lambda _: self.select_unlabeled())

        controls = widgets.VBox(
            [
                self._selector,
                widgets.HBox(tone_buttons),
                widgets.HBox([custom_tone, assign_custom_button]),
                widgets.HBox([clear_button, unlabeled_button]),
                self._status,
            ]
        )
        widget = widgets.HBox([controls, self._figure]) if self._figure is not None else controls
        self._refresh()
        display(widget)
        return widget

    def _plot_data_for_word(self, word: WordPitch) -> tuple[pd.DataFrame, str] | None:
        data = (
            word.resampled
            if self.use_resampled and word.resampled is not None and self.column in word.resampled.columns
            else word.data
        )
        if data is None or self.column not in data.columns:
            return None
        x_col = "time_norm" if "time_norm" in data.columns else "time"
        if x_col not in data.columns:
            return None
        return data, x_col

    def _selector_options(self) -> list[tuple[str, int]]:
        return [(self._label_for_word(index, word), index) for index, word in enumerate(self.word_list)]

    def _make_tone_button(self, tone: str, widgets: Any) -> Any:
        button = widgets.Button(description=str(tone), button_style="primary")
        button.on_click(lambda _: self.assign(tone))
        return button

    def _label_for_word(self, index: int, word: WordPitch) -> str:
        tone = word.tone if word.tone is not None else "-"
        return f"{index}: {word.name} [{tone}]"

    def _refresh(self) -> None:
        if self._selector is not None:
            selected = tuple(index for index in self.selected_indices if index < len(self.word_list))
            self._selector.options = self._selector_options()
            self._selector.value = selected
        self._refresh_status()
        self._refresh_figure_style()

    def _refresh_status(self) -> None:
        if self._status is None:
            return
        summary = self.word_list.tone_summary()
        parts = [f"{row.tone}: {row.count}" for row in summary.itertuples(index=False)]
        self._status.value = " / ".join(parts)

    def _refresh_figure_style(self) -> None:
        selected = set(self.selected_indices)
        for index, trace in self._traces_by_index.items():
            word = self.word_list[index]
            color = self._tone_color(word.tone)
            trace.line.color = color
            trace.marker.color = color
            trace.line.width = 4 if index in selected else 2
            trace.opacity = 1.0 if index in selected else 0.45

    def _tone_color(self, tone: Any) -> str:
        if tone is None:
            return "#9aa0a6"
        known_tones = self.tones or [str(tone)]
        key = str(tone)
        if key not in known_tones:
            known_tones = known_tones + [key]
        return self._palette[known_tones.index(key) % len(self._palette)]


class WordPitchListSelection:
    """Notebook helper for manually splitting a WordPitchList into kept/deleted items."""

    def __init__(
        self,
        word_list: WordPitchList,
        *,
        column: str,
        use_resampled: bool,
        mode: str,
        marker_size: int,
        line_width: int,
        alpha: float,
        height: int,
        title: str | None,
    ) -> None:
        self.word_list = word_list
        self.column = column
        self.use_resampled = use_resampled
        self.mode = mode
        self.marker_size = marker_size
        self.line_width = line_width
        self.alpha = alpha
        self.height = height
        self.title = title
        self.deleted_indices: list[int] = []
        self.kept: WordPitchList | None = None
        self.deleted: WordPitchList | None = None
        self._deleted_set: set[int] = set()
        self._figure: Any | None = None
        self._status: Any | None = None
        self._output: Any | None = None
        self._traces_by_index: dict[int, Any] = {}

    @property
    def deleted_names(self) -> list[str]:
        return [self.word_list[index].name for index in self.deleted_indices]

    @property
    def kept_indices(self) -> list[int]:
        return [index for index in range(len(self.word_list)) if index not in self._deleted_set]

    @property
    def kept_names(self) -> list[str]:
        return [self.word_list[index].name for index in self.kept_indices]

    def delete(self, index: int) -> None:
        self._validate_index(index)
        if index in self._deleted_set:
            return
        self._deleted_set.add(index)
        self.deleted_indices.append(index)
        trace = self._traces_by_index.get(index)
        if trace is not None:
            trace.visible = False
        self._refresh()

    def undo(self) -> None:
        if not self.deleted_indices:
            return
        index = self.deleted_indices.pop()
        self._deleted_set.remove(index)
        trace = self._traces_by_index.get(index)
        if trace is not None:
            trace.visible = True
        self._refresh()

    def reset(self) -> None:
        while self.deleted_indices:
            self.undo()

    def kept_list(self, *, name: str | None = None) -> WordPitchList:
        return self._build_list(self.kept_indices, name=name or _derived_name(self.word_list.name, "kept"))

    def deleted_list(self, *, name: str | None = None) -> WordPitchList:
        return self._build_list(self.deleted_indices, name=name or _derived_name(self.word_list.name, "deleted"))

    def to_lists(
        self,
        *,
        kept_name: str | None = None,
        deleted_name: str | None = None,
    ) -> tuple[WordPitchList, WordPitchList]:
        self._sync_valid_flags()
        self.kept = self.kept_list(name=kept_name)
        self.deleted = self.deleted_list(name=deleted_name)
        return self.kept, self.deleted

    def show(self) -> Any:
        try:
            import plotly.graph_objects as go
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError as exc:
            raise RuntimeError(
                "Interactive selection requires plotly, ipywidgets, and IPython in a notebook."
            ) from exc

        figure = go.FigureWidget()
        self._figure = figure
        self._traces_by_index = {}

        for index, word in enumerate(self.word_list):
            plot_data = self._plot_data_for_word(word)
            if plot_data is None:
                continue
            data, x_col = plot_data
            trace = go.Scatter(
                x=data[x_col],
                y=data[self.column],
                mode=self.mode,
                name=f"{index}: {word.name}",
                opacity=self.alpha,
                line={"width": self.line_width},
                marker={"size": self.marker_size},
                hovertemplate=(
                    f"{index}: {word.name}<br>"
                    f"{x_col}: %{{x:.6g}}<br>"
                    f"{self.column}: %{{y:.6g}}<extra></extra>"
                ),
            )
            figure.add_trace(trace)
            figure.data[-1].on_click(self._make_click_handler(index))
            self._traces_by_index[index] = figure.data[-1]

        figure.update_layout(
            title=self.title or self.word_list.name or "WordPitchList manual selection",
            xaxis_title="time_norm or time",
            yaxis_title=self.column,
            height=self.height,
            template="plotly_white",
            hovermode="closest",
        )

        undo_button = widgets.Button(description="撤销", button_style="warning")
        build_button = widgets.Button(description="生成列表", button_style="success")
        reset_button = widgets.Button(description="全部恢复")
        self._status = widgets.HTML()
        self._output = widgets.Output()

        undo_button.on_click(lambda _: self.undo())
        reset_button.on_click(lambda _: self.reset())
        build_button.on_click(lambda _: self._build_lists_from_button())

        controls = widgets.HBox([undo_button, build_button, reset_button, self._status])
        widget = widgets.VBox([controls, figure, self._output])
        self._refresh()
        display(widget)
        return widget

    def _build_list(self, indices: Iterable[int], *, name: str | None) -> WordPitchList:
        return WordPitchList(
            words=[self.word_list[index].copy() for index in indices],
            name=name,
            metadata={
                **self.word_list.metadata.copy(),
                "selection_source": self.word_list.name,
                "selection_column": self.column,
                "deleted_indices": self.deleted_indices.copy(),
            },
        )

    def _plot_data_for_word(self, word: WordPitch) -> tuple[pd.DataFrame, str] | None:
        data = (
            word.resampled
            if self.use_resampled and word.resampled is not None and self.column in word.resampled.columns
            else word.data
        )
        if data is None or self.column not in data.columns:
            return None
        x_col = "time_norm" if "time_norm" in data.columns else "time"
        if x_col not in data.columns:
            return None
        return data, x_col

    def _make_click_handler(self, index: int) -> Callable[[Any, Any, Any], None]:
        def handle_click(trace: Any, points: Any, state: Any) -> None:
            if getattr(points, "point_inds", None):
                self.delete(index)

        return handle_click

    def _build_lists_from_button(self) -> None:
        self.to_lists()
        self._refresh()
        if self._output is None:
            return
        with self._output:
            self._output.clear_output()
            print(f"已生成: selection.kept ({len(self.kept or [])})")
            print(f"已生成: selection.deleted ({len(self.deleted or [])})")

    def _refresh(self) -> None:
        if self._status is not None:
            self._status.value = (
                f"保留 {len(self.kept_indices)} 条，"
                f"删除 {len(self.deleted_indices)} 条"
            )

    def _sync_valid_flags(self) -> None:
        for index, word in enumerate(self.word_list):
            word.valid = index not in self._deleted_set

    def _validate_index(self, index: int) -> None:
        if index < 0 or index >= len(self.word_list):
            raise IndexError(index)


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool)) or value is None


def _is_missing_scalar(value: Any) -> bool:
    """Return whether a scalar metadata value represents missing data."""
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def _is_saved_word_list_folder(folder: Path) -> bool:
    return (folder / "metadata.json").exists()


def _matches_all_filters(word: WordPitch, criteria: dict[str, Any]) -> bool:
    return all(_matches_filter(word, key, value) for key, value in criteria.items())


def _matches_filter(word: WordPitch, key: str, expected: Any) -> bool:
    field, operator = _split_filter_key(key)
    actual = word.valid if field == "valid" else word.metadata.get(field)

    if operator == "eq":
        if _is_filter_collection(expected):
            return actual in expected
        return actual == expected
    if operator == "ne":
        if _is_filter_collection(expected):
            return actual not in expected
        return actual != expected
    if operator == "in":
        return actual in expected
    if operator == "notin":
        return actual not in expected

    raise ValueError(f"Unsupported filter operator: {operator!r}.")


def _split_filter_key(key: str) -> tuple[str, str]:
    if key.endswith("_not") and len(key) > len("_not"):
        return key[: -len("_not")], "ne"
    if "__" not in key:
        return key, "eq"
    field, operator = key.rsplit("__", 1)
    if not field:
        raise ValueError(f"Invalid filter key: {key!r}.")
    return field, operator


def _is_filter_collection(value: Any) -> bool:
    return isinstance(value, (list, tuple, set, frozenset))


def _safe_folder_name(name: Any) -> str:
    text = str(name).strip()
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        text = text.replace(char, "_")
    text = text.strip(" .")
    return text or "word_pitch_list"


def _read_csv_or_empty(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _derived_name(name: str | None, suffix: str) -> str:
    return f"{name}_{suffix}" if name else suffix

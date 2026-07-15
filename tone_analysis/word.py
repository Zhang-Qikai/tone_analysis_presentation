from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any
import wave

import numpy as np
import pandas as pd

from .extraction import extract_pitch_from_wav


@dataclass
class WordPitch:
    """One word/token with its wav path, metadata, and pitch table."""

    name: str
    wav_path: str | Path | None = None
    data: pd.DataFrame | None = None
    resampled: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    valid: bool = True

    def __post_init__(self) -> None:
        if self.wav_path is not None:
            self.wav_path = str(Path(self.wav_path))
        if self.data is not None:
            self.data = self.data.copy()
        if self.resampled is not None:
            self.resampled = self.resampled.copy()

    @classmethod
    def from_wav(
        cls,
        wav_path: str | Path,
        *,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        **extract_kwargs: Any,
    ) -> "WordPitch":
        if "extract" in extract_kwargs:
            raise TypeError("from_wav() always extracts pitch data; remove extract=...")

        wav_path = Path(wav_path)
        word = cls(name=name or wav_path.stem, wav_path=wav_path, metadata=metadata or {})
        word.extract_f0(**extract_kwargs)
        return word

    def copy(self) -> "WordPitch":
        return WordPitch(
            name=self.name,
            wav_path=self.wav_path,
            data=None if self.data is None else self.data.copy(),
            resampled=None if self.resampled is None else self.resampled.copy(),
            metadata=self.metadata.copy(),
            valid=self.valid,
        )

    @property
    def tone(self) -> Any:
        return self.metadata.get("tone")

    @tone.setter
    def tone(self, value: Any) -> None:
        self.metadata["tone"] = value

    def extract_f0(self, **kwargs: Any) -> "WordPitch":
        if self.wav_path is None:
            raise ValueError(f"{self.name!r} does not have a wav_path.")
        self.data = extract_pitch_from_wav(self.wav_path, **kwargs)
        return self

    def trim(
        self,
        *,
        start: float | None = None,
        end: float | None = None,
        relative: bool = False,
        reset_time: bool = False,
    ) -> "WordPitch":
        """Trim rows by time.

        If relative=True, start/end are fractions between 0 and 1.
        """
        data = self._require_data()
        if data.empty:
            return self

        t_min = float(data["time"].min())
        t_max = float(data["time"].max())
        duration = t_max - t_min

        abs_start = t_min if start is None else float(start)
        abs_end = t_max if end is None else float(end)
        if relative:
            abs_start = t_min + abs_start * duration
            abs_end = t_min + abs_end * duration

        trimmed = data[(data["time"] >= abs_start) & (data["time"] <= abs_end)].copy()
        if reset_time and not trimmed.empty:
            trimmed["time"] = trimmed["time"] - float(trimmed["time"].min())
        self.data = trimmed.reset_index(drop=True)
        return self

    def clean_f0(
        self,
        *,
        min_f0: float = 75,
        max_f0: float = 500,
        source_col: str = "f0_raw",
        target_col: str = "f0_clean",
        interpolate: bool = False,
        max_gap: int | None = None,
    ) -> "WordPitch":
        data = self._require_data()
        self._require_column(source_col)

        values = data[source_col].astype(float).copy()
        values = values.where(values.between(min_f0, max_f0), np.nan)
        values = values.where(values > 0, np.nan)

        if interpolate:
            values = values.interpolate(
                method="linear",
                limit=max_gap,
                limit_direction="both",
            )

        self.data = data.copy()
        self.data[target_col] = values
        return self

    def log_f0(
        self,
        *,
        source_col: str = "f0_clean",
        target_col: str = "f0_log",
    ) -> "WordPitch":
        data = self._require_data()
        self._require_column(source_col)
        values = data[source_col].astype(float)

        self.data = data.copy()
        self.data[target_col] = np.log10(values.where(values > 0))
        return self

    def spectrogram(
        self,
        *,
        window_length: float = 0.025,
        hop_length: float = 0.005,
        max_freq: float | None = 5000,
        min_db: float = -80,
    ) -> dict[str, Any]:
        """Compute a temporary dB spectrogram from this word's wav file.

        The result is not stored on the object. Time values are STFT frame
        centers in seconds, so they align with the pitch track's time axis.
        """
        if self.wav_path is None:
            raise ValueError(f"{self.name!r} does not have a wav_path.")
        if window_length <= 0:
            raise ValueError("window_length must be positive.")
        if hop_length <= 0:
            raise ValueError("hop_length must be positive.")
        if max_freq is not None and max_freq <= 0:
            raise ValueError("max_freq must be positive when set.")
        if min_db >= 0:
            raise ValueError("min_db must be negative.")

        samples, sample_rate = _read_wav_samples(self.wav_path)
        samples = samples.astype(float)
        if samples.size == 0:
            raise ValueError(f"{self.name!r} has an empty wav file.")
        audio = samples.mean(axis=1)

        frame_size = max(1, int(round(window_length * sample_rate)))
        hop_size = max(1, int(round(hop_length * sample_rate)))
        if len(audio) < frame_size:
            audio = np.pad(audio, (0, frame_size - len(audio)))

        n_frames = 1 + (len(audio) - frame_size) // hop_size
        frame_starts = np.arange(n_frames) * hop_size
        window = np.hanning(frame_size)
        frames = np.empty((n_frames, frame_size), dtype=float)
        for index, start in enumerate(frame_starts):
            frames[index] = audio[start : start + frame_size] * window

        spectrum = np.fft.rfft(frames, axis=1)
        power = np.abs(spectrum) ** 2
        frequencies = np.fft.rfftfreq(frame_size, d=1 / sample_rate)
        times = (frame_starts + frame_size / 2) / sample_rate

        if max_freq is not None:
            keep = frequencies <= float(max_freq)
            frequencies = frequencies[keep]
            power = power[:, keep]

        if power.size == 0:
            power_db = np.empty((0, len(times)), dtype=float)
        else:
            reference = float(np.nanmax(power))
            if not np.isfinite(reference) or reference <= 0:
                power_db = np.full(power.T.shape, float(min_db), dtype=float)
            else:
                power_db = 10 * np.log10(np.maximum(power.T, np.finfo(float).tiny) / reference)
                power_db = np.maximum(power_db, float(min_db))

        return {
            "time": times,
            "frequency": frequencies,
            "power_db": power_db,
            "sample_rate": int(sample_rate),
        }

    def find_stable(
        self,
        *,
        source_col: str = "f0_log",
        target_col: str = "stable_f0",
        max_step: float = 0.04,
        max_slope_change: float | None = None,
        window: int = 5,
        max_range: float = 0.08,
        min_length: int = 5,
        max_gap: int = 2,
    ) -> "WordPitch":
        """Keep the most stable segment from a log/transformed F0 column.

        Candidate segments are split when one of three conditions is met:
        adjacent F0 values differ by more than max_step, the slope before and
        after a point differs by more than max_slope_change, or a NaN gap is
        longer than max_gap. The best remaining segment is copied to target_col
        and all other rows are set to NaN.
        """
        data = self._require_data()
        self._require_column(source_col)
        if max_step < 0:
            raise ValueError("max_step must be non-negative.")
        if max_slope_change is None:
            max_slope_change = max_range
        if max_slope_change < 0:
            raise ValueError("max_slope_change must be non-negative.")
        if window < 1:
            raise ValueError("window must be at least 1.")
        if max_range < 0:
            raise ValueError("max_range must be non-negative.")
        if min_length < 1:
            raise ValueError("min_length must be at least 1.")
        if max_gap < 0:
            raise ValueError("max_gap must be non-negative.")

        values = data[source_col].astype(float)
        best_segment = _find_best_stable_segment(
            values=values,
            max_step=max_step,
            max_slope_change=max_slope_change,
            max_gap=max_gap,
            min_length=min_length,
        )

        stable = pd.Series(np.nan, index=data.index, dtype=float)
        if best_segment is not None:
            start, end = best_segment
            stable.iloc[start : end + 1] = values.iloc[start : end + 1]

        self.data = data.copy()
        self.data[target_col] = stable
        return self

    def set_stable_f0_range(
        self,
        start: float | None = None,
        end: float | None = None,
        *,
        source_col: str = "f0_log",
        target_col: str = "stable_f0",
        time_col: str = "time",
    ) -> "WordPitch":
        """Replace stable F0 with the source values inside one time range.

        Passing both start and end as None clears target_col, which represents
        an empty manual selection.
        """
        data = self._require_data()
        self._require_column(time_col)
        self._require_column(source_col)

        if (start is None) != (end is None):
            raise ValueError("start and end must both be set, or both be None.")

        stable = pd.Series(np.nan, index=data.index, dtype=float)
        if start is not None and end is not None:
            left = float(start)
            right = float(end)
            if right < left:
                left, right = right, left
            times = data[time_col].astype(float)
            selected = times.between(left, right, inclusive="both")
            stable.loc[selected] = data.loc[selected, source_col].astype(float)

        self.data = data.copy()
        self.data[target_col] = stable
        return self

    def edit_stable_f0_interactive(
        self,
        *,
        log_col: str = "f0_log",
        stable_col: str = "stable_f0",
        time_col: str = "time",
        title: str | None = None,
        height: int = 520,
        show_spectrogram: bool = True,
        spectrogram_mode: str = "overlay",
        spectrogram_kwargs: dict[str, Any] | None = None,
        show: bool = True,
    ) -> "WordPitchStableF0Editor":
        """Interactively choose one stable F0 range and save it to this word."""
        editor = WordPitchStableF0Editor(
            self,
            log_col=log_col,
            stable_col=stable_col,
            time_col=time_col,
            title=title,
            height=height,
            show_spectrogram=show_spectrogram,
            spectrogram_mode=spectrogram_mode,
            spectrogram_kwargs=spectrogram_kwargs,
        )
        if show:
            editor.show()
        return editor

    def z_normalize(
        self,
        *,
        source_col: str = "f0_clean",
        target_col: str = "f0_norm",
    ) -> "WordPitch":
        data = self._require_data()
        self._require_column(source_col)
        values = data[source_col].astype(float)
        scale = values.std(skipna=True)
        normalized = (values - values.mean(skipna=True)) / scale if scale else values * np.nan

        self.data = data.copy()
        self.data[target_col] = normalized
        return self

    def t_normalize(
        self,
        *,
        source_col: str = "stable_f0",
        target_col: str = "f0_t_norm",
        min_f0: float,
        max_f0: float,
    ) -> "WordPitch":
        data = self._require_data()
        self._require_column(source_col)
        if max_f0 == min_f0:
            raise ValueError("max_f0 and min_f0 must be different.")

        values = data[source_col].astype(float)
        normalized = ((values - min_f0) / (max_f0 - min_f0)) * 5

        self.data = data.copy()
        self.data[target_col] = normalized
        return self

    def resample(
        self,
        *,
        n_points: int = 5,
        source_col: str = "f0_norm",
        target_col: str | None = None,
        time_col: str = "time_norm",
    ) -> "WordPitch":
        """Select evenly spaced interior points from an existing f0 curve."""
        data = self._require_data()
        self._require_column(source_col)
        if n_points < 1:
            raise ValueError("n_points must be at least 1.")

        target_col = target_col or source_col

        valid = data[["time", source_col]].dropna().sort_values("time").reset_index(drop=True)
        if len(valid) < n_points + 2:
            raise ValueError(
                f"{self.name!r} needs at least {n_points + 2} valid rows to select "
                f"{n_points} interior resample points, but only has {len(valid)}."
            )

        interior = valid.iloc[1:-1].reset_index(drop=True)
        if n_points == 1:
            selected_positions = np.array([len(interior) // 2])
        else:
            selected_positions = np.rint(
                np.linspace(0, len(interior) - 1, n_points)
            ).astype(int)

        selected = interior.iloc[selected_positions].copy().reset_index(drop=True)
        t_min = float(valid["time"].min())
        t_max = float(valid["time"].max())
        if t_max != t_min:
            selected[time_col] = (selected["time"] - t_min) / (t_max - t_min)
        else:
            selected[time_col] = 0.0
        if target_col != source_col:
            selected = selected.rename(columns={source_col: target_col})
        new_data = selected[["time", time_col, target_col]].copy()

        for key, value in self.metadata.items():
            if _is_scalar(value):
                new_data[key] = value
        self.resampled = new_data
        return self

    def plot(
        self,
        *,
        column: str | None = None,
        ax: Any | None = None,
        ylim: tuple[float, float] | None = None,
        show: bool = True,
        **plot_kwargs: Any,
    ) -> Any:
        column = column or self.preferred_f0_column()
        data = self._data_for_column(column)

        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots()

        x_col = "time_norm" if "time_norm" in data.columns else "time"
        ax.plot(data[x_col], data[column], label=self.name, **plot_kwargs)
        ax.set_title(self.name)
        ax.set_xlabel(x_col)
        ax.set_ylabel(column)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend()

        if show:
            import matplotlib.pyplot as plt

            plt.show()
        return ax

    def plot_raw_f0_interactive(
        self,
        *,
        raw_col: str | None = None,
        clean_col: str | None = None,
        time_col: str = "time",
        title: str | None = None,
        show: bool = True,
        include_plotlyjs: bool | str = True,
        height: int = 520,
    ) -> Any:
        """Interactively inspect raw and cleaned F0 values in a notebook."""
        data = self._require_data()
        raw_col = raw_col or _first_existing_column(data, ("f0_raw", "raw_f0"))
        clean_col = clean_col or _first_existing_column(data, ("f0_clean", "clean_f0"))
        return self._interactive_f0_plot(
            columns=[raw_col, clean_col],
            labels={raw_col: "f0_raw", clean_col: "f0_clean"},
            time_col=time_col,
            y_label="F0",
            title=title or self.name,
            show=show,
            include_plotlyjs=include_plotlyjs,
            height=height,
        )

    def plot_trim_f0_interactive(
        self,
        *,
        log_col: str = "f0_log",
        stable_col: str = "stable_f0",
        time_col: str = "time",
        title: str | None = None,
        show: bool = True,
        include_plotlyjs: bool | str = True,
        height: int = 520,
    ) -> Any:
        """Interactively inspect log F0 and stable F0 values in a notebook."""
        data = self._require_data()
        self._require_column(log_col)
        slope_change = _point_slope_change(data[log_col].astype(float))
        return self._interactive_f0_plot(
            columns=[log_col, stable_col],
            labels={log_col: "log f0", stable_col: "stable f0"},
            hover_data={"slope_change": slope_change},
            time_col=time_col,
            y_label="log10 pitch",
            title=title or self.name,
            show=show,
            include_plotlyjs=include_plotlyjs,
            height=height,
        )

    def play(self) -> Any:
        """Play or display the associated wav file in notebooks."""
        if self.wav_path is None:
            raise ValueError(f"{self.name!r} does not have a wav_path.")

        try:
            from IPython.display import Audio, display

            audio = Audio(filename=self.wav_path)
            display(audio)
            return audio
        except ImportError as exc:
            raise RuntimeError(
                "Audio playback is available in IPython/Jupyter. "
                f"The wav file is: {self.wav_path}"
            ) from exc

    def _interactive_f0_plot(
        self,
        *,
        columns: list[str],
        time_col: str,
        y_label: str,
        title: str,
        show: bool,
        include_plotlyjs: bool | str,
        height: int,
        labels: dict[str, str] | None = None,
        hover_data: dict[str, pd.Series] | None = None,
    ) -> Any:
        data = self._require_data()
        self._require_column(time_col)
        for column in columns:
            self._require_column(column)
        hover_data = hover_data or {}
        for label, values in hover_data.items():
            if len(values) != len(data):
                raise ValueError(f"hover_data {label!r} must have the same length as the pitch data.")

        try:
            import plotly.graph_objects as go
        except ImportError as exc:
            raise RuntimeError(
                "Interactive notebook plots require plotly. Install it with: pip install plotly"
            ) from exc

        labels = labels or {}
        fig = go.Figure()
        customdata = None
        hover_lines = ""
        if hover_data:
            customdata = np.column_stack(
                [
                    pd.Series(values, index=data.index).to_numpy(dtype=float)
                    for values in hover_data.values()
                ]
            )
            hover_lines = "".join(
                f"{escape(label)}: %{{customdata[{index}]:.6g}}<br>"
                for index, label in enumerate(hover_data)
            )
        for index, column in enumerate(columns):
            label = labels.get(column, column)
            fig.add_trace(
                go.Scatter(
                    x=data[time_col],
                    y=data[column],
                    mode="lines+markers",
                    name=label,
                    legendrank=index,
                    opacity=0.95,
                    line={"width": 2},
                    marker={"size": 8},
                    customdata=customdata,
                    hovertemplate=(
                        f"{escape(label)}<br>"
                        f"{escape(time_col)}: %{{x:.6g}}<br>"
                        f"{escape(column)}: %{{y:.6g}}<br>"
                        f"{hover_lines}"
                        "<extra></extra>"
                    ),
                )
            )

        fig.update_layout(
            title=title,
            xaxis_title=time_col,
            yaxis_title=y_label,
            hovermode="closest",
            template="plotly_white",
        )

        html = fig.to_html(
            full_html=True,
            include_plotlyjs=include_plotlyjs,
        )

        try:
            from IPython.display import HTML, display
        except ImportError:
            return html

        iframe = (
            f'<iframe srcdoc="{escape(html, quote=True)}" '
            f'width="100%" height="{height}" '
            f'style="border: 0; width: 100%; height: {height}px;"></iframe>'
        )
        html_obj = HTML(iframe)
        if show:
            display(html_obj)
            return None
        return html_obj

    def preferred_f0_column(self) -> str:
        for col in ("f0_t_norm", "f0_norm", "stable_f0", "f0_log", "f0_clean", "f0_raw"):
            if self.resampled is not None and col in self.resampled.columns:
                return col
            if self.data is not None and col in self.data.columns:
                return col
        raise ValueError("No f0 column found.")

    def _data_for_column(self, column: str) -> pd.DataFrame:
        if self.resampled is not None and column in self.resampled.columns:
            return self.resampled
        self._require_column(column)
        return self._require_data()

    def _require_data(self) -> pd.DataFrame:
        if self.data is None:
            raise ValueError(f"{self.name!r} does not have pitch data yet.")
        return self.data

    def _require_column(self, column: str) -> None:
        data = self._require_data()
        if column not in data.columns:
            raise ValueError(f"{self.name!r} does not have column {column!r}.")


class WordPitchStableF0Editor:
    """Notebook helper for manually replacing one WordPitch stable F0 range."""

    def __init__(
        self,
        word: WordPitch,
        *,
        log_col: str,
        stable_col: str,
        time_col: str,
        title: str | None,
        height: int,
        show_spectrogram: bool,
        spectrogram_mode: str,
        spectrogram_kwargs: dict[str, Any] | None,
    ) -> None:
        data = word._require_data()
        word._require_column(log_col)
        word._require_column(time_col)
        if spectrogram_mode not in {"overlay", "separate"}:
            raise ValueError("spectrogram_mode must be 'overlay' or 'separate'.")

        self.word = word
        self.log_col = log_col
        self.stable_col = stable_col
        self.time_col = time_col
        self.title = title
        self.height = height
        self.show_spectrogram = show_spectrogram
        self.spectrogram_mode = spectrogram_mode
        self.spectrogram_kwargs = dict(spectrogram_kwargs or {})
        self._spectrogram_message: str | None = None
        self._preview_existing_stable = stable_col in data.columns
        self.start, self.end = _stable_f0_time_range(
            data,
            stable_col=stable_col,
            time_col=time_col,
        )
        self.saved = False
        self._pending_clicks: list[float] = []
        self._figure: Any | None = None
        self._stable_trace: Any | None = None
        self._status: Any | None = None

    def select(self, start: float, end: float) -> "WordPitchStableF0Editor":
        left = float(start)
        right = float(end)
        if right < left:
            left, right = right, left
        self.start = left
        self.end = right
        self.saved = False
        self._preview_existing_stable = False
        self._pending_clicks = []
        self._refresh()
        return self

    def clear(self) -> "WordPitchStableF0Editor":
        self.start = None
        self.end = None
        self.saved = False
        self._preview_existing_stable = False
        self._pending_clicks = []
        self._refresh()
        return self

    def save(self) -> "WordPitchStableF0Editor":
        self.word.set_stable_f0_range(
            self.start,
            self.end,
            source_col=self.log_col,
            target_col=self.stable_col,
            time_col=self.time_col,
        )
        self.saved = True
        self._preview_existing_stable = True
        self._refresh()
        return self

    def show(self) -> Any:
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError as exc:
            raise RuntimeError(
                "Stable F0 editing requires plotly, ipywidgets, and IPython in a notebook."
            ) from exc

        data = self.word._require_data()
        spectrogram = self._spectrogram_for_display() if self.show_spectrogram else None
        use_separate = self.show_spectrogram and self.spectrogram_mode == "separate"
        use_overlay = self.show_spectrogram and self.spectrogram_mode == "overlay"
        if use_separate:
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
        self._figure = figure

        log_trace = go.Scatter(
            x=data[self.time_col],
            y=_display_f0_values(data[self.log_col], log_scale=not use_overlay),
            mode="lines+markers",
            name="f0" if use_overlay else "log f0",
            yaxis="y2" if use_overlay else None,
            line={"width": 2, "color": "#1f77b4"},
            marker={"size": 7, "color": "#1f77b4"},
            hovertemplate=(
                f"{'f0' if use_overlay else 'log f0'}<br>"
                f"{escape(self.time_col)}: %{{x:.6g}}<br>"
                f"{'Hz' if use_overlay else escape(self.log_col)}: %{{y:.6g}}<extra></extra>"
            ),
        )
        if use_separate:
            figure.add_trace(log_trace, row=1, col=1)
        else:
            figure.add_trace(log_trace)
        figure.data[-1].on_click(self._handle_click)

        stable_trace = go.Scatter(
            x=data[self.time_col],
            y=self._stable_values_for_selection(log_scale=not use_overlay),
            mode="lines+markers",
            name="stable f0" if use_overlay else "stable log f0",
            yaxis="y2" if use_overlay else None,
            line={"width": 4, "color": "#d62728"},
            marker={"size": 8, "color": "#d62728"},
            hovertemplate=(
                f"stable f0<br>"
                f"{escape(self.time_col)}: %{{x:.6g}}<br>"
                f"{'Hz' if use_overlay else escape(self.stable_col)}: %{{y:.6g}}<extra></extra>"
            ),
        )
        if use_separate:
            figure.add_trace(stable_trace, row=1, col=1)
        else:
            figure.add_trace(stable_trace)
        self._stable_trace = figure.data[-1]

        if self.show_spectrogram and spectrogram is not None:
            heatmap = go.Heatmap(
                x=spectrogram["time"],
                y=spectrogram["frequency"],
                z=spectrogram["power_db"],
                colorscale="Gray",
                zmin=self.spectrogram_kwargs.get("min_db", -80),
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
            else:
                figure.add_trace(heatmap)
                figure.data = (figure.data[-1], *figure.data[:-1])

        figure.update_layout(
            title=self.title or f"{self.word.name} stable F0 editor",
            height=self.height,
            template="plotly_white",
            hovermode="closest",
        )
        if use_separate:
            figure.update_yaxes(title_text="log10 pitch", row=1, col=1)
            figure.update_yaxes(title_text="frequency (Hz)", row=2, col=1)
            figure.update_xaxes(title_text=self.time_col, row=2, col=1)
        elif use_overlay:
            figure.update_xaxes(title_text=self.time_col)
            figure.update_yaxes(title_text="spectrogram frequency (Hz)")
            figure.update_layout(
                yaxis2={
                    "title": "f0 (Hz)",
                    "overlaying": "y",
                    "side": "right",
                    "range": _display_f0_range(
                        data[self.log_col],
                        self._stable_values_for_selection(log_scale=True),
                        log_scale=False,
                    ),
                    "showgrid": False,
                }
            )
        else:
            figure.update_xaxes(title_text=self.time_col)
            figure.update_yaxes(title_text="log10 pitch")

        save_button = widgets.Button(description="Save", button_style="success")
        clear_button = widgets.Button(description="Empty selection")
        reset_button = widgets.Button(description="Reset clicks")
        self._status = widgets.HTML()

        save_button.on_click(lambda _: self.save())
        clear_button.on_click(lambda _: self.clear())
        reset_button.on_click(lambda _: self._reset_clicks())

        controls = widgets.HBox([save_button, clear_button, reset_button, self._status])
        widget = widgets.VBox([controls, figure])
        self._refresh()
        display(widget)
        return widget

    def _spectrogram_for_display(self) -> dict[str, Any] | None:
        try:
            self._spectrogram_message = None
            return self.word.spectrogram(**self.spectrogram_kwargs)
        except (RuntimeError, ValueError) as exc:
            self._spectrogram_message = str(exc)
            return None

    def _handle_click(self, trace: Any, points: Any, state: Any) -> None:
        point_inds = getattr(points, "point_inds", None)
        if not point_inds:
            return

        data = self.word._require_data()
        time_value = float(data[self.time_col].iloc[point_inds[0]])
        self._pending_clicks.append(time_value)
        if len(self._pending_clicks) == 1:
            self.start = time_value
            self.end = time_value
            self.saved = False
            self._preview_existing_stable = False
            self._refresh()
            return

        self.select(self._pending_clicks[0], self._pending_clicks[1])

    def _reset_clicks(self) -> None:
        self._pending_clicks = []
        self.saved = False
        self._refresh()

    def _stable_values_for_selection(self, *, log_scale: bool = True) -> pd.Series:
        data = self.word._require_data()
        if self._preview_existing_stable and self.stable_col in data.columns:
            return _display_f0_values(data[self.stable_col], log_scale=log_scale)

        values = pd.Series(np.nan, index=data.index, dtype=float)
        if self.start is None or self.end is None:
            return values

        left = min(self.start, self.end)
        right = max(self.start, self.end)
        times = data[self.time_col].astype(float)
        selected = times.between(left, right, inclusive="both")
        values.loc[selected] = data.loc[selected, self.log_col].astype(float)
        return _display_f0_values(values, log_scale=log_scale)

    def _refresh(self) -> None:
        if self._stable_trace is not None:
            log_scale = not (self.show_spectrogram and self.spectrogram_mode == "overlay")
            self._stable_trace.y = self._stable_values_for_selection(log_scale=log_scale)
        self._refresh_selection_shape()
        self._refresh_status()

    def _refresh_selection_shape(self) -> None:
        if self._figure is None:
            return
        if self.start is None or self.end is None:
            self._figure.layout.shapes = ()
            return

        left = min(self.start, self.end)
        right = max(self.start, self.end)
        self._figure.layout.shapes = (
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

    def _refresh_status(self) -> None:
        if self._status is None:
            return
        if self.start is None or self.end is None:
            selected = "empty selection"
        else:
            selected = f"selected {min(self.start, self.end):.6g} to {max(self.start, self.end):.6g}"
        save_state = "saved" if self.saved else "not saved"
        click_state = ""
        if len(self._pending_clicks) == 1:
            click_state = " / choose end"
        spectrogram_state = ""
        if self._spectrogram_message:
            spectrogram_state = f" / spectrogram: {escape(self._spectrogram_message)}"
        self._status.value = f"{escape(selected)} / {save_state}{click_state}{spectrogram_state}"


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool)) or value is None


def _first_existing_column(data: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    for column in candidates:
        if column in data.columns:
            return column
    raise ValueError(f"None of these columns were found: {', '.join(candidates)}.")


def _read_wav_samples(wav_path: str | Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf

        samples, sample_rate = sf.read(wav_path, always_2d=True)
        return samples, int(sample_rate)
    except ImportError:
        return _read_pcm_wav_samples(wav_path)


def _read_pcm_wav_samples(wav_path: str | Path) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(wav_path), "rb") as wav:
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            frame_count = wav.getnframes()
            raw = wav.readframes(frame_count)
    except wave.Error as exc:
        raise RuntimeError(
            "This wav format requires soundfile. Install it with: pip install soundfile"
        ) from exc

    if sample_width == 1:
        values = np.frombuffer(raw, dtype=np.uint8).astype(float)
        values = (values - 128) / 128
    elif sample_width == 2:
        values = np.frombuffer(raw, dtype="<i2").astype(float) / np.iinfo(np.int16).max
    elif sample_width == 4:
        values = np.frombuffer(raw, dtype="<i4").astype(float) / np.iinfo(np.int32).max
    else:
        raise RuntimeError(
            "This wav sample width requires soundfile. Install it with: pip install soundfile"
        )

    if channels < 1:
        raise ValueError(f"{wav_path!s} has no audio channels.")
    return values.reshape(-1, channels), int(sample_rate)


def _stable_f0_time_range(
    data: pd.DataFrame,
    *,
    stable_col: str,
    time_col: str,
) -> tuple[float | None, float | None]:
    if stable_col not in data.columns:
        return None, None

    values = data[stable_col].astype(float)
    times = data[time_col].astype(float)
    selected = values.notna() & np.isfinite(values) & times.notna() & np.isfinite(times)
    if not selected.any():
        return None, None
    return float(times.loc[selected].min()), float(times.loc[selected].max())


def _display_f0_values(values: pd.Series, *, log_scale: bool) -> pd.Series:
    values = values.astype(float)
    if log_scale:
        return values
    return 10 ** values


def _display_f0_range(
    *series_items: pd.Series,
    log_scale: bool,
) -> list[float] | None:
    values = []
    for item in series_items:
        display_values = _display_f0_values(item, log_scale=log_scale)
        finite_values = display_values[np.isfinite(display_values)]
        if not finite_values.empty:
            values.append(finite_values)
    if not values:
        return None

    all_values = pd.concat(values, ignore_index=True)
    low = float(all_values.min())
    high = float(all_values.max())
    if high == low:
        padding = max(abs(high) * 0.08, 1.0)
    else:
        padding = (high - low) * 0.12
    return [low - padding, high + padding]


def _find_best_stable_segment(
    *,
    values: pd.Series,
    max_step: float,
    max_slope_change: float,
    max_gap: int,
    min_length: int,
) -> tuple[int, int] | None:
    value_array = values.to_numpy(dtype=float)
    finite_array = np.isfinite(value_array)
    break_after = _stable_breakpoints(
        value_array,
        finite_array=finite_array,
        max_step=max_step,
        max_slope_change=max_slope_change,
    )
    segments: list[tuple[int, int]] = []
    start: int | None = None
    last_finite: int | None = None

    def close_segment(end: int) -> None:
        if start is not None and np.count_nonzero(finite_array[start : end + 1]) >= min_length:
            segments.append((start, end))

    for position, is_finite in enumerate(finite_array):
        if not is_finite:
            continue

        if start is None:
            start = position
            last_finite = position
            continue

        assert last_finite is not None
        gap = position - last_finite - 1
        has_break = bool(np.any(break_after[last_finite:position]))
        if gap > max_gap or has_break:
            close_segment(last_finite)
            start = position

        last_finite = position

    if start is not None and last_finite is not None:
        close_segment(last_finite)

    if not segments:
        return None

    def segment_score(segment: tuple[int, int]) -> tuple[int, float, float, float]:
        segment_slice = slice(segment[0], segment[1] + 1)
        segment_values = value_array[segment_slice]
        reliable_values = segment_values[np.isfinite(segment_values)]
        detrended_std = _linear_detrended_std(reliable_values)
        slope_change = _mean_abs_slope_change(reliable_values)
        return (
            len(reliable_values),
            -slope_change,
            -detrended_std,
            -float(np.nanmax(reliable_values) - np.nanmin(reliable_values)),
        )

    return max(segments, key=segment_score)


def _stable_breakpoints(
    values: np.ndarray,
    *,
    finite_array: np.ndarray,
    max_step: float,
    max_slope_change: float,
) -> np.ndarray:
    break_after = np.zeros(max(len(values) - 1, 0), dtype=bool)
    if len(values) < 2:
        return break_after

    for position in range(len(values) - 1):
        if not finite_array[position] or not finite_array[position + 1]:
            continue
        if abs(values[position + 1] - values[position]) > max_step:
            break_after[position] = True

    for position in range(1, len(values) - 1):
        if not (
            finite_array[position - 1]
            and finite_array[position]
            and finite_array[position + 1]
        ):
            continue

        previous_slope = values[position] - values[position - 1]
        next_slope = values[position + 1] - values[position]
        if abs(next_slope - previous_slope) > max_slope_change:
            break_after[position - 1] = True
            break_after[position] = True

    return break_after


def _linear_detrended_std(values: np.ndarray) -> float:
    if len(values) == 0:
        return float("inf")
    if len(values) < 3:
        return 0.0

    x = np.arange(len(values), dtype=float)
    slope, intercept = np.polyfit(x, values, deg=1)
    residuals = values - (slope * x + intercept)
    return float(np.nanstd(residuals))


def _mean_abs_slope_change(values: np.ndarray) -> float:
    if len(values) < 3:
        return 0.0

    slopes = np.diff(values)
    return float(np.nanmean(np.abs(np.diff(slopes))))


def _point_slope_change(values: pd.Series) -> pd.Series:
    value_array = values.to_numpy(dtype=float)
    slope_change = np.full(len(value_array), np.nan, dtype=float)

    for position in range(1, len(value_array) - 1):
        left = value_array[position - 1]
        current = value_array[position]
        right = value_array[position + 1]
        if not (np.isfinite(left) and np.isfinite(current) and np.isfinite(right)):
            continue

        previous_slope = current - left
        next_slope = right - current
        slope_change[position] = abs(next_slope - previous_slope)

    return pd.Series(slope_change, index=values.index, dtype=float)

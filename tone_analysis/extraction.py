from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def extract_pitch_from_wav(
    wav_path: str | Path,
    *,
    time_step: float = 0.01,
    pitch_floor: float = 75,
    pitch_ceiling: float = 600,
    pitch_method: str = "pitch",
    max_number_of_candidates: int | None = None,
    very_accurate: bool | None = None,
    silence_threshold: float | None = None,
    voicing_threshold: float | None = None,
    octave_cost: float | None = None,
    octave_jump_cost: float | None = None,
    voiced_unvoiced_cost: float | None = None,
) -> pd.DataFrame:
    """Extract an f0 track from a wav file using praat-parselmouth."""
    try:
        import parselmouth
    except ImportError as exc:
        raise ImportError(
            "praat-parselmouth is required for pitch extraction. "
            "Install it with: pip install praat-parselmouth"
        ) from exc

    wav_path = Path(wav_path)
    sound = parselmouth.Sound(str(wav_path))
    ac_kwargs = {
        "max_number_of_candidates": max_number_of_candidates,
        "very_accurate": very_accurate,
        "silence_threshold": silence_threshold,
        "voicing_threshold": voicing_threshold,
        "octave_cost": octave_cost,
        "octave_jump_cost": octave_jump_cost,
        "voiced_unvoiced_cost": voiced_unvoiced_cost,
    }
    use_ac = pitch_method.lower() in {"ac", "autocorrelation", "to_pitch_ac"} or any(
        value is not None for value in ac_kwargs.values()
    )

    if use_ac:
        pitch = sound.to_pitch_ac(
            time_step=time_step,
            pitch_floor=pitch_floor,
            pitch_ceiling=pitch_ceiling,
            **{key: value for key, value in ac_kwargs.items() if value is not None},
        )
    elif pitch_method.lower() in {"pitch", "default", "to_pitch"}:
        pitch = sound.to_pitch(
            time_step=time_step,
            pitch_floor=pitch_floor,
            pitch_ceiling=pitch_ceiling,
        )
    else:
        raise ValueError("pitch_method must be 'pitch' or 'ac'.")

    times = pitch.xs()
    values = pitch.selected_array["frequency"].astype(float)
    values = np.where(values <= 0, np.nan, values)

    return pd.DataFrame({"time": times, "f0_raw": values})

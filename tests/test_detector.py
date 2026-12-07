from __future__ import annotations

from pathlib import Path

import pytest

from turn_taking.config import TurnConfig, load_turn_config
from turn_taking.detector import TurnTakingDetector, compute_turn_score
from turn_taking.models import (
    FEATURE_AUXILIARY_END,
    FEATURE_CONTINUATION,
    FEATURE_FINAL_PARTICLE,
    FEATURE_POLITE_END,
    FEATURE_VERB_END,
    Utterance,
)


@pytest.fixture(scope="module")
def detector() -> TurnTakingDetector:
    return TurnTakingDetector(load_turn_config())


def _utt(text: str, utt_id: str = "utt_001", is_valid: bool = True) -> Utterance:
    return Utterance(
        utterance_id=utt_id,
        speaker_id="person1",
        cluster_key="c1",
        start_s=0.0,
        end_s=1.5,
        text=text,
        model_name="faster-whisper-small-int8",
        is_valid=is_valid,
    )


def test_no_double_counting_of_base_ending_features() -> None:
    cfg = TurnConfig()
    # 丁寧表現(0.80)と助動詞終止形(0.70)が同時検出されても最大値 0.80 のみ採用
    score = compute_turn_score([FEATURE_POLITE_END, FEATURE_AUXILIARY_END], cfg)
    assert score == pytest.approx(0.80)


def test_score_clamped_between_zero_and_one() -> None:
    cfg = TurnConfig()
    assert compute_turn_score([FEATURE_CONTINUATION], cfg) == 0.0
    assert (
        compute_turn_score(
            [FEATURE_POLITE_END, FEATURE_FINAL_PARTICLE, "QUESTION"], cfg
        )
        == 1.0
    )


def test_detector_candidates_and_non_candidates(detector: TurnTakingDetector) -> None:
    r_verb = detector.detect(_utt("今日は大学に行く"))
    assert r_verb.score == pytest.approx(0.70)
    assert r_verb.is_turn_candidate is True

    r_multi = detector.detect(_utt("そうなんだね"))
    assert r_multi.score == pytest.approx(0.90)
    assert r_multi.is_turn_candidate is True

    r_noun = detector.detect(_utt("それが今回の目的"))
    assert r_noun.score == pytest.approx(0.60)
    assert r_noun.is_turn_candidate is True

    r_cont = detector.detect(_utt("それを実装して"))
    assert r_cont.score == pytest.approx(0.00)
    assert r_cont.is_turn_candidate is False

    r_kedo = detector.detect(_utt("面白いけど"))
    assert r_kedo.score == pytest.approx(0.30)
    assert r_kedo.is_turn_candidate is False

    r_bc = detector.detect(_utt("うん"))
    assert r_bc.is_turn_candidate is False

    r_filler = detector.detect(_utt("えーと"))
    assert r_filler.is_turn_candidate is False


def test_invalid_asr_result_is_not_candidate(detector: TurnTakingDetector) -> None:
    res = detector.detect(_utt("明日行きます", is_valid=False))
    assert res.utterance.is_valid is False
    assert res.is_turn_candidate is False


def test_toml_config_load_and_override(tmp_path: Path) -> None:
    cfg_default = load_turn_config(Path("turn_config.toml"))
    assert cfg_default.detector.threshold == pytest.approx(0.60)
    assert cfg_default.detector.transition_window_ms == 2000
    assert cfg_default.linguistics.split_mode == "C"

    # CLI閾値上書き
    cfg_override = load_turn_config(Path("turn_config.toml"), threshold_override=0.75)
    assert cfg_override.detector.threshold == pytest.approx(0.75)

    # ラウンドトリップ書き出し・再読込
    saved = tmp_path / "turn_config_used.toml"
    saved.write_text(cfg_override.to_toml(), encoding="utf-8")
    reloaded = load_turn_config(saved)
    assert reloaded.detector.threshold == pytest.approx(0.75)
    assert reloaded.weights.polite_end == pytest.approx(0.80)


def test_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_turn_config(tmp_path / "does_not_exist.toml")


def test_reevaluate_changes_threshold_without_reanalyzing(
    detector: TurnTakingDetector,
) -> None:
    results = [
        detector.detect(_utt("今回の目的", "u1")),  # 0.60
        detector.detect(_utt("明日行く", "u2")),  # 0.70
        detector.detect(_utt("明日行きます", "u3")),  # 0.80
    ]

    low_cfg = load_turn_config(threshold_override=0.50)
    res_low = TurnTakingDetector.reevaluate(results, low_cfg)
    assert [r.is_turn_candidate for r in res_low] == [True, True, True]

    high_cfg = load_turn_config(threshold_override=0.75)
    res_high = TurnTakingDetector.reevaluate(results, high_cfg)
    assert [r.is_turn_candidate for r in res_high] == [False, False, True]

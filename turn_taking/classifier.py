from __future__ import annotations

from .models import (
    ALL_FEATURES,
    AnalysisResult,
    ClassificationResult,
    FEATURE_ADJECTIVE_END,
    FEATURE_AUXILIARY_END,
    FEATURE_BACKCHANNEL,
    FEATURE_CONTINUATION,
    FEATURE_FILLER,
    FEATURE_FINAL_PARTICLE,
    FEATURE_NOUN_END,
    FEATURE_POLITE_END,
    FEATURE_QUESTION,
    FEATURE_UNKNOWN,
    FEATURE_VERB_END,
    TokenInfo,
)

# 8.3 終助詞の候補集合（表記揺れを含む）
FINAL_PARTICLE_SURFACES: frozenset[str] = frozenset(
    {
        "ね",
        "ねえ",
        "ねー",
        "よ",
        "よー",
        "よね",
        "な",
        "なあ",
        "なー",
        "かな",
        "か",
        "ぞ",
        "ぜ",
        "さ",
        "さー",
        "わ",
        "かい",
        "っけ",
    }
)

# 疑問を表す終助詞
QUESTION_PARTICLES: frozenset[str] = frozenset({"か", "かい", "っけ"})

# 疑問詞（末尾の「の」「かな」等と組み合わせて疑問表現を補助判定）
INTERROGATIVE_WORDS: frozenset[str] = frozenset(
    {
        "どう",
        "なに",
        "なん",
        "何",
        "いつ",
        "何時",
        "どこ",
        "何処",
        "だれ",
        "誰",
        "なぜ",
        "何故",
        "なんで",
        "どれ",
        "どの",
        "いくつ",
        "いくら",
        "どんな",
    }
)

# 8.4 継続表現のうち、直前に終止形述語が来得る接続助詞
CLAUSE_CONJUNCTION_SURFACES: frozenset[str] = frozenset(
    {"けど", "けれど", "から", "し", "が", "のに"}
)

# 8.5 相づち辞書（初期辞書）
BACKCHANNEL_SURFACES: frozenset[str] = frozenset(
    {
        "うん",
        "はい",
        "はーい",
        "ええ",
        "そう",
        "なるほど",
        "ふーん",
        "へー",
    }
)
BACKCHANNEL_NORMALIZED: frozenset[str] = frozenset(
    {
        "うん",
        "はい",
        "ええ",
        "成る程",
    }
)

# 8.5 フィラー辞書（初期辞書）
FILLER_SURFACES: frozenset[str] = frozenset(
    {
        "あー",
        "えー",
        "えっと",
        "えーと",
        "えーっと",
        "あのー",
        "うーん",
        "んー",
    }
)
FILLER_NORMALIZED: frozenset[str] = frozenset(
    {
        "あー",
        "えー",
        "えーと",
        "あのー",
    }
)


def _is_filler_token(tok: TokenInfo) -> bool:
    if tok.pos == "感動詞" and tok.pos_detail1 == "フィラー":
        return True
    if tok.surface in FILLER_SURFACES:
        return True
    if tok.pos == "感動詞" and tok.normalized_form in FILLER_NORMALIZED:
        return True
    return False


def _is_backchannel_token(tok: TokenInfo) -> bool:
    if tok.surface in BACKCHANNEL_SURFACES:
        return True
    if tok.normalized_form in BACKCHANNEL_NORMALIZED and tok.pos in ("感動詞", "副詞"):
        return True
    return False


def _classify_filler_and_backchannel_span(
    tokens: list[TokenInfo],
) -> tuple[bool, bool]:
    """発話全体がフィラーのみ、または相づち（＋フィラー）のみかを判定する。

    SudachiPy が「えーと、あのー」を ('えー', フィラー) + ('と', 格助詞) に
    分割するケースにも対応する。
    """
    if not tokens:
        return False, False

    has_filler = False
    has_backchannel = False
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        # 「えー」+「と」のような分割フィラーをまとめる
        if (
            _is_filler_token(tok)
            and idx + 1 < n
            and tokens[idx + 1].surface == "と"
            and tokens[idx + 1].pos == "助詞"
            and tok.surface in ("えー", "え", "えっ")
        ):
            has_filler = True
            idx += 2
            continue

        if _is_filler_token(tok):
            has_filler = True
            idx += 1
            continue

        if _is_backchannel_token(tok):
            has_backchannel = True
            idx += 1
            continue

        # 相づち・フィラー以外の語が含まれる
        return False, False

    if has_backchannel:
        return True, False
    if has_filler:
        return False, True
    return False, False


def _is_final_particle(tok: TokenInfo) -> bool:
    if tok.pos == "助詞" and tok.pos_detail1 == "終助詞":
        return True
    if tok.pos == "助詞" and (
        tok.surface in FINAL_PARTICLE_SURFACES
        or tok.normalized_form in FINAL_PARTICLE_SURFACES
    ):
        # 格助詞の「から」「で」等は終助詞扱いしない
        if tok.pos_detail1 in ("終助詞", "間投助詞", "副助詞"):
            return True
    # 口語的な長音伸長（例: 「ねー」「よー」「なー」が感動詞扱いになる場合の保険）
    if tok.surface in {"ねー", "ねえ", "よー", "なあ", "なー", "よね"} and tok.pos in (
        "助詞",
        "感動詞",
    ):
        return True
    return False


def _is_polite_auxiliary(tok: TokenInfo) -> bool:
    return tok.pos == "助動詞" and (
        tok.conjugation_type in ("助動詞-マス", "助動詞-デス")
        or tok.dictionary_form in ("ます", "です")
    )


def _has_interrogative_word(tokens: list[TokenInfo]) -> bool:
    for tok in tokens:
        if (
            tok.surface in INTERROGATIVE_WORDS
            or tok.dictionary_form in INTERROGATIVE_WORDS
            or tok.normalized_form in INTERROGATIVE_WORDS
        ):
            return True
    return False


def _extract_predicate_or_noun_features(
    tokens: list[TokenInfo],
    features: set[str],
    allow_noun_end: bool,
) -> None:
    if not tokens:
        return
    last = tokens[-1]
    prev = tokens[-2] if len(tokens) >= 2 else None

    # 丁寧表現（ます / です / ましょう / ました / でした / ません）
    if _is_polite_auxiliary(last) and (
        last.is_terminal_conjugation or last.conjugation_form == "意志推量形"
    ):
        features.add(FEATURE_POLITE_END)
    elif (
        last.pos == "助動詞"
        and last.is_terminal_conjugation
        and prev is not None
        and _is_polite_auxiliary(prev)
    ):
        features.add(FEATURE_POLITE_END)

    # 終止形（動詞・形容詞・助動詞）
    if last.pos == "動詞" and last.is_terminal_conjugation:
        features.add(FEATURE_VERB_END)
    elif last.pos == "形容詞" and last.is_terminal_conjugation:
        features.add(FEATURE_ADJECTIVE_END)
    elif last.pos == "助動詞" and last.is_terminal_conjugation:
        features.add(FEATURE_AUXILIARY_END)
    elif allow_noun_end and last.pos == "名詞":
        features.add(FEATURE_NOUN_END)


class UtteranceClassifier:
    """形態素解析結果から発話末尾の言語的特徴をマルチラベル分類する"""

    def classify(self, analysis: AnalysisResult) -> ClassificationResult:
        tokens = analysis.meaningful_tokens
        if not tokens:
            return ClassificationResult(
                features=[FEATURE_UNKNOWN],
                is_backchannel=False,
                is_filler=False,
                last_surface="",
                last_pos="",
                last_conjugation="",
            )

        last_tok = tokens[-1]
        last_surface = last_tok.surface
        last_pos = last_tok.pos_label
        last_conjugation = last_tok.conjugation_form

        # 1. 発話全体が相づち／フィラーの場合
        is_whole_backchannel, is_whole_filler = _classify_filler_and_backchannel_span(
            tokens
        )
        if is_whole_backchannel:
            features_list = [FEATURE_BACKCHANNEL]
            if analysis.has_question_mark:
                features_list.append(FEATURE_QUESTION)
            return ClassificationResult(
                features=features_list,
                is_backchannel=True,
                is_filler=False,
                last_surface=last_surface,
                last_pos=last_pos,
                last_conjugation=last_conjugation,
            )

        if is_whole_filler:
            return ClassificationResult(
                features=[FEATURE_FILLER],
                is_backchannel=False,
                is_filler=True,
                last_surface=last_surface,
                last_pos=last_pos,
                last_conjugation=last_conjugation,
            )

        features: set[str] = set()
        is_filler = False

        # 末尾がフィラーで途切れている場合（例: 「それは、えーと」）
        if _is_filler_token(last_tok) or (
            len(tokens) >= 2
            and _is_filler_token(tokens[-2])
            and last_tok.surface == "と"
            and last_tok.pos == "助詞"
            and tokens[-2].surface in ("えー", "え", "えっ")
        ):
            features.add(FEATURE_FILLER)
            is_filler = True

        # 2. 疑問符による疑問表現の検出
        if analysis.has_question_mark:
            features.add(FEATURE_QUESTION)

        # 3. 末尾の終助詞（連続出現を含む）を抽出
        trailing_particles: list[TokenInfo] = []
        core_end = len(tokens)
        while core_end > 0 and _is_final_particle(tokens[core_end - 1]):
            trailing_particles.append(tokens[core_end - 1])
            core_end -= 1
        trailing_particles.reverse()

        if trailing_particles:
            features.add(FEATURE_FINAL_PARTICLE)
            last_particle = trailing_particles[-1]
            # 「か」「かい」「っけ」で終わる場合は疑問表現
            if (
                last_particle.surface in QUESTION_PARTICLES
                or last_particle.normalized_form in QUESTION_PARTICLES
            ):
                features.add(FEATURE_QUESTION)
            # 疑問詞＋「の」（終助詞）も疑問表現（例: 「どうするの」「それってどうなの」）
            elif last_particle.surface == "の" and _has_interrogative_word(
                tokens[:core_end]
            ):
                features.add(FEATURE_QUESTION)

        core_tokens = tokens[:core_end]

        # 4. 継続・言いさし表現の検出
        is_continuation = False
        inspect_tokens_for_predicate: list[TokenInfo] | None = core_tokens

        if core_tokens and not is_filler:
            c_last = core_tokens[-1]
            c_prev = core_tokens[-2] if len(core_tokens) >= 2 else None

            # 「〜という」「〜っていう」
            if (
                c_prev is not None
                and c_prev.pos == "助詞"
                and c_prev.surface in ("と", "って")
                and c_last.pos == "動詞"
                and (c_last.normalized_form == "言う" or c_last.dictionary_form == "いう")
            ):
                features.add(FEATURE_CONTINUATION)
                is_continuation = True
                inspect_tokens_for_predicate = None

            # 「〜ので」「〜んで」
            elif (
                c_prev is not None
                and c_prev.pos == "助詞"
                and c_prev.surface in ("の", "ん")
                and c_last.surface == "で"
            ):
                features.add(FEATURE_CONTINUATION)
                is_continuation = True
                inspect_tokens_for_predicate = None

            # 「〜けれども」「〜けども」
            elif (
                c_prev is not None
                and c_prev.pos == "助詞"
                and c_prev.pos_detail1 == "接続助詞"
                and c_prev.surface in ("けど", "けれど")
                and c_last.surface == "も"
            ):
                features.add(FEATURE_CONTINUATION)
                is_continuation = True
                inspect_tokens_for_predicate = core_tokens[:-2]

            # 接続助詞（けど / けれど / から / て / で / し / が / のに / ながら / ば 等）
            elif c_last.pos == "助詞" and c_last.pos_detail1 == "接続助詞":
                features.add(FEATURE_CONTINUATION)
                is_continuation = True
                if (
                    c_last.surface in CLAUSE_CONJUNCTION_SURFACES
                    or c_last.normalized_form in CLAUSE_CONJUNCTION_SURFACES
                ):
                    inspect_tokens_for_predicate = core_tokens[:-1]
                else:
                    inspect_tokens_for_predicate = None

            # 「〜たり」「〜だり」
            elif c_last.pos == "助詞" and c_last.surface in ("たり", "だり"):
                features.add(FEATURE_CONTINUATION)
                is_continuation = True
                inspect_tokens_for_predicate = None

            # 末尾の「から」（格助詞扱いになった場合も含む）
            elif c_last.pos == "助詞" and c_last.surface == "から":
                features.add(FEATURE_CONTINUATION)
                is_continuation = True
                inspect_tokens_for_predicate = core_tokens[:-1]

            # 末尾の「で」（例: 「それで」「静かで」）
            elif c_last.surface == "で" and (
                c_last.pos == "助詞"
                or (
                    c_last.pos == "助動詞"
                    and c_last.conjugation_form.startswith("連用形")
                )
            ):
                features.add(FEATURE_CONTINUATION)
                is_continuation = True
                inspect_tokens_for_predicate = None

        # 5. 述語終止形・丁寧表現・体言止めの検出
        if inspect_tokens_for_predicate and not is_filler:
            _extract_predicate_or_noun_features(
                inspect_tokens_for_predicate,
                features=features,
                allow_noun_end=not is_continuation,
            )

        # 6. いずれの特徴も該当しない場合は UNKNOWN
        if not features:
            ordered_features = [FEATURE_UNKNOWN]
        else:
            ordered_features = [f for f in ALL_FEATURES if f in features]

        return ClassificationResult(
            features=ordered_features,
            is_backchannel=False,
            is_filler=is_filler,
            last_surface=last_surface,
            last_pos=last_pos,
            last_conjugation=last_conjugation,
        )

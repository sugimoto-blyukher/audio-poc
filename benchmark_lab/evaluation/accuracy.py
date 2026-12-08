from collections import Counter
from statistics import mean


def overlaps(left, right):
    return max(0.0, min(left["end_s"], right["end_s"]) - max(left["start_s"], right["start_s"]))


def align(predictions, references):
    """Use reciprocal, unique maximum overlap to exclude ambiguous matches."""
    def best(row, candidates):
        ranked = sorted(((overlaps(row, other), idx) for idx, other in enumerate(candidates)),
                        reverse=True)
        if not ranked or ranked[0][0] == 0:
            return None
        if len(ranked) > 1 and abs(ranked[0][0] - ranked[1][0]) < 1e-9:
            return None
        return ranked[0][1]

    pairs = []
    for index, row in enumerate(predictions):
        match = best(row, references)
        if match is not None and best(references[match], predictions) == index:
            pairs.append((row, references[match]))
    return pairs


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def prf(emit, name, tp, fp, fn, count):
    emit(f"{name}_precision", ratio(tp, tp + fp), "ratio", count)
    emit(f"{name}_recall", ratio(tp, tp + fn), "ratio", count)
    emit(f"{name}_f1", ratio(2 * tp, 2 * tp + fp + fn), "ratio", count)


def transcription(emit, rows, pairs):
    from jiwer import process_characters
    from asr_core import normalize_ja

    emit("empty_output_rate", ratio(sum(not row["text"].strip() for row in rows), len(rows)),
         "ratio", len(rows))
    texts = [(normalize_ja(ref["text"]), normalize_ja(row["text"]))
             for row, ref in pairs if ref.get("text") is not None]
    for limit in (None, 5, 10):
        scores = [process_characters(ref[-limit:], hyp[-limit:]) if limit else
                  process_characters(ref, hyp) for ref, hyp in texts]
        name = f"tail_cer_{limit}" if limit else "cer"
        emit(name, mean(score.cer for score in scores) if scores else None,
             "ratio", len(scores))
        if limit is None:
            emit("micro_cer", ratio(sum(s.substitutions + s.deletions + s.insertions for s in scores),
                                    sum(s.hits + s.substitutions + s.deletions for s in scores)),
                 "ratio", len(scores))
            for (row, _), score in zip(
                ((row, ref) for row, ref in pairs if ref.get("text") is not None), scores
            ):
                row["utterance_cer"] = score.cer
    emit("tail_exact_match", ratio(sum(ref[-5:] == hyp[-5:] for ref, hyp in texts), len(texts)),
         "ratio", len(texts))
    found = inserted = expected = 0
    for ref, hyp in texts:
        for filler in ("えっと", "えーと", "あの", "あっ", "えー", "うーん"):
            ref_count, hyp_count = ref.count(filler), hyp.count(filler)
            found += min(ref_count, hyp_count)
            inserted += max(0, hyp_count - ref_count)
            expected += ref_count
    emit("filler_recall", ratio(found, expected), "ratio", expected)
    emit("filler_insertions", inserted if texts else None, "count", len(texts))


def active_spans(predictions, references):
    """Produce durations and active rows on the shared continuous time axis."""
    events = {}
    for group, rows in enumerate((predictions, references)):
        for idx, row in enumerate(rows):
            if row["end_s"] <= row["start_s"]:
                continue
            events.setdefault(row["start_s"], []).append((group, idx, True))
            events.setdefault(row["end_s"], []).append((group, idx, False))
    active = [set(), set()]
    previous = None
    for point, changes in sorted(events.items()):
        if previous is not None:
            yield point - previous, [predictions[i] for i in active[0]], [
                references[i] for i in active[1]
            ]
        for group, idx, add in changes:
            (active[group].add if add else active[group].remove)(idx)
        previous = point


def vad_accuracy(emit, segments, refs, duration):
    if refs is None:
        for key in ("vad_miss_rate", "vad_false_alarm_rate", "vad_precision", "vad_recall",
                    "vad_f1", "vad_start_error", "vad_end_error", "vad_alignment_excluded"):
            emit(key, None, "ms" if key.endswith("error") else
                 ("count" if key.endswith("excluded") else "ratio"), 0)
        return
    tp = fp = fn = 0.0
    for span, hyp, ref in active_spans(segments, refs):
        tp += span if hyp and ref else 0
        fp += span if hyp and not ref else 0
        fn += span if ref and not hyp else 0
    emit("vad_miss_rate", ratio(fn, fn + tp), "ratio", len(refs))
    emit("vad_false_alarm_rate", ratio(fp, max(0, duration - fn - tp)), "ratio", len(refs))
    prf(emit, "vad", tp, fp, fn, len(refs))
    pairs = align(segments, refs)
    for edge in ("start", "end"):
        errors = [abs(row[f"{edge}_s"] - ref[f"{edge}_s"]) * 1000 for row, ref in pairs]
        emit(f"vad_{edge}_error", mean(errors) if errors else None, "ms", len(errors))
    emit("vad_alignment_excluded", len(segments) - len(pairs), "count", len(segments))


def diarization(emit, rows, refs):
    speakers = Counter(row["speaker_id"] for row in rows)
    emit("speaker_count", len(speakers), "count", len(rows))
    for label, count in sorted(speakers.items()):
        emit(f"speaker_utterances:{label}", count, "count", count)
        emit(f"speaker_time:{label}", sum(row["end_s"] - row["start_s"] for row in rows
                                         if row["speaker_id"] == label), "s", count)
    emit("speaker_changes", sum(a["speaker_id"] != b["speaker_id"] for a, b in zip(rows, rows[1:])),
         "count", max(0, len(rows) - 1))
    emit("speaker_relabels", sum(row["relabelled"] for row in rows), "count", len(rows))
    if not refs or any(not row.get("speaker_id") for row in refs):
        emit("der", None, "ratio", 0)
        return

    from scipy.optimize import linear_sum_assignment
    import numpy as np

    expected = sorted({row["speaker_id"] for row in refs})
    predicted = sorted(speakers)
    mapping = np.zeros((len(expected), len(predicted)))
    missed = extra = overlap = excluded = 0.0
    for span, hyp, ref in active_spans(rows, refs):
        if len(ref) > 1 or len(hyp) > 1:
            excluded += span
        elif hyp and ref:
            mapping[expected.index(ref[0]["speaker_id"]), predicted.index(hyp[0]["speaker_id"])] += span
            overlap += span
        elif hyp:
            extra += span
        elif ref:
            missed += span
    indices = linear_sum_assignment(mapping, maximize=True)
    emit("der", ratio(missed + extra + max(0.0, overlap - mapping[indices].sum()),
                      missed + overlap), "ratio", len(refs))
    emit("der_excluded_overlap", excluded, "s", len(refs))


def linguistics(emit, events, refs, *, features=True, turns=True, detector=None):
    from turn_taking.models import ALL_FEATURES

    pairs = align(events, refs or [])
    if features:
        counts = Counter(feature for row in events for feature in row["features"])
        for feature in sorted(set(ALL_FEATURES) | counts.keys()):
            emit(f"feature_count:{feature}", counts[feature], "count", len(events))
            labeled = [(feature in row["features"], feature in ref["features"])
                       for row, ref in pairs if ref.get("features") is not None]
            prf(emit, f"feature:{feature}", sum(h and r for h, r in labeled),
                sum(h and not r for h, r in labeled), sum(r and not h for h, r in labeled), len(labeled))
    if turns:
        candidates = [row for row in events if row["is_turn_candidate"]]
        if detector is not None:
            eligible = [row for row in events if row["is_valid"] and
                        row["reason"] != "max_duration" and
                        not (detector.exclude_fillers and row["is_filler"]) and
                        not (detector.exclude_backchannels and row["is_backchannel"])]
            for threshold in (0.25, 0.50, 0.60, 0.75):
                emit(f"turn_candidates_at:{threshold:.2f}",
                     sum(row["score"] >= threshold for row in eligible), "count", len(events))
        emit("turn_candidates", len(candidates), "count", len(events))
        emit("turn_candidate_rate", ratio(len(candidates), len(events)), "ratio", len(events))
        known = [row for row in candidates if isinstance(row.get("transition_within_window"), bool)]
        transitions = sum(row["transition_within_window"] for row in known)
        emit("turn_candidate_transitions", transitions if known else None, "count", len(known))
        emit("turn_candidate_transition_rate", ratio(transitions, len(known)), "ratio", len(known))
        for feature in sorted({feature for row in events for feature in row["features"]}):
            group = [row for row in events if feature in row["features"] and
                     isinstance(row.get("transition_within_window"), bool)]
            emit(f"feature_transition_rate:{feature}",
                 ratio(sum(row["transition_within_window"] for row in group), len(group)),
                 "ratio", len(group))
        labeled = [(row["is_turn_candidate"], ref["turn_candidate"]) for row, ref in pairs
                   if type(ref.get("turn_candidate")) is bool]
        prf(emit, "turn", sum(h and r for h, r in labeled), sum(h and not r for h, r in labeled),
            sum(r and not h for h, r in labeled), len(labeled))

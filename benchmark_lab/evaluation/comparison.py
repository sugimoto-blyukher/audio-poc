from itertools import combinations

from .accuracy import align, ratio


def feature_agreement(cases: list[tuple]) -> list[dict]:
    output = []
    for (left, left_rows), (right, right_rows) in combinations(cases, 2):
        if (left.sample.sample_id != right.sample.sample_id or left.model == right.model
                or left.repetition != right.repetition):
            continue
        pairs = align(left_rows, right_rows)
        count = len(pairs)
        output.append({
            "sample_id": left.sample.sample_id,
            "repetition": left.repetition,
            "left_case": left.case_id,
            "right_case": right.case_id,
            "left_model": left.model,
            "right_model": right.model,
            "aligned_count": count,
            "left_excluded": len(left_rows) - count,
            "right_excluded": len(right_rows) - count,
            "feature_agreement": ratio(sum(set(a["features"]) == set(b["features"])
                                           for a, b in pairs), count),
        })
    return output

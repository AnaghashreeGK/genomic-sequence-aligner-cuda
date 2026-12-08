def summarize_variants(variants: list[dict], min_qual: int = 10) -> dict:
    """Filters alignments by quality threshold and calculates Ti/Tv ratio metrics."""
    transitions = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    filtered = [v for v in variants if v.get("score", 0) >= min_qual]

    ti_count = 0
    tv_count = 0
    for v in filtered:
        pair = (v["ref"].upper(), v["alt"].upper())
        if pair in transitions:
            ti_count += 1
        elif pair[0] != pair[1]:
            tv_count += 1

    ti_tv_ratio = round(ti_count / tv_count, 2) if tv_count > 0 else float(ti_count)
    return {
        "total_input": len(variants),
        "passed_filter": len(filtered),
        "transitions": ti_count,
        "transversions": tv_count,
        "ti_tv_ratio": ti_tv_ratio,
    }

if __name__ == "__main__":
    sample = [
        {"pos": 100, "ref": "A", "alt": "G", "score": 18},
        {"pos": 200, "ref": "A", "alt": "T", "score": 14},
        {"pos": 300, "ref": "C", "alt": "T", "score": 6},
    ]
    print(summarize_variants(sample))

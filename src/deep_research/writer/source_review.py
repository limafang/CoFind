"""Build a bounded, citation-matched evidence packet without model summaries.

This is source provenance, not independent fact verification. Only successful tool
results enter the packet; query text and assistant prose are never evidence.
"""

import html
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

from ..researcher.session_archive import cited_urls, recorded_excerpts, save_search_results


LINK = re.compile(r"\[[^\]]+\]\((https?://[^\s)]+)\)")


def _key(url):
    try:
        value = urlsplit(html.unescape(url))
    except ValueError:
        return None
    if not value.netloc or value.username or value.password:
        return None
    query = tuple(
        sorted((k, v) for k, v in parse_qsl(value.query) if not k.lower().startswith("utm_"))
    )
    return value.netloc.lower(), unquote(value.path).rstrip("/"), query


def _terms(text):
    terms = set(re.findall(r"\d+(?:[.,]\d+)*%?|[^\W\d_]{4,}", text.casefold()))
    # In scripts without spaces a sentence-length "word" rarely recurs.
    for segment in re.findall(r"[\u3040-\u30ff\u3400-\u9fff]+", text):
        terms.update(segment[i : i + 2] for i in range(len(segment) - 1))
    return terms


def relevant_excerpt(text, context, limit):
    """Extract literal windows, retaining their order. No generated summaries."""
    if len(text) <= limit:
        return text
    if limit <= 0:
        return ""
    terms = _terms(context)
    marker = "\n[...]\n"
    width = min(900, limit)
    # Slide by half a window so facts near a boundary still have context.
    spans = []
    for start in range(0, len(text), max(1, width // 2)):
        end = min(start + width, len(text))
        overlap = _terms(text[start:end]) & terms
        score = sum(3 if term[0].isdigit() else 1 for term in overlap)
        spans.append((-score, start, end))
        if end == len(text):
            break
    selected = []
    left = limit
    for _, start, end in sorted(spans):
        if any(start < b and a < end for a, b in selected):
            continue
        available = left - (len(marker) if selected else 0)
        if selected and available < 100:
            break
        end = min(end, start + available)
        selected.append((start, end))
        left = available - (end - start)
    return marker.join(text[a:b] for a, b in sorted(selected))


def cited_excerpts(
    draft, sources, total_chars=32000, *, records=None, supplement="", revisit=False
):
    """Match the citing paragraph back to original text, even beyond the draft packet."""
    contexts = defaultdict(list)
    for paragraph in draft.splitlines():
        for sid in set(re.findall(r"\[\[(S[1-9]\d*)\]\]", paragraph)):
            contexts[sid].append(paragraph)
    base = _extract(contexts, sources, total_chars, records)
    if not supplement:
        return base
    # Reserve the original windows. Only new sources may use a second
    # packet, capped at the same size. Match whole recorded URLs only.
    index = {s["url"]: s["source_id"] for s in sources if s["source_id"] not in contexts}
    unseen = set(index.values())
    extra = defaultdict(list)
    for paragraph in supplement.splitlines():
        ids = set(re.findall(r"\[\[(S[1-9]\d*)\]\]", paragraph))
        ids.update(index[url] for url in cited_urls(paragraph, index))
        for sid in ids & unseen:
            extra[sid].append(paragraph)
    added = _extract(extra, sources, total_chars, records)
    remaining = total_chars - sum(len(x["excerpt"]) for x in added)
    if revisit and remaining > 0:
        _revisit(base, sources, supplement, records, remaining)
    return base + added


def _revisit(base, sources, supplement, records, remaining):
    # Preserve every original quote and new URL. Spend only unallocated space
    # on additional passages from the same recorded source.
    by_id = {r["source_id"]: r for r in base if r["truncated"]}
    index = {s["url"]: s["source_id"] for s in sources if s["source_id"] in by_id}
    if not index:
        return
    contexts = defaultdict(set)
    for paragraph in supplement.splitlines():
        ids = set(re.findall(r"\[\[(S[1-9]\d*)\]\]", paragraph))
        ids.update(index[url] for url in cited_urls(paragraph, index))
        for sid in ids & by_id.keys():
            novel = _terms(paragraph) - _terms(by_id[sid]["excerpt"])
            if novel:
                contexts[sid].update(novel)
    marker = "\n[...]\n"
    for row in _extract(contexts, sources, remaining, records):
        sid = row["source_id"]
        target = by_id[sid]
        for snippet in row["excerpt"].split(marker):
            snippet = snippet[: max(0, remaining - len(marker))]
            if not (_terms(snippet) & contexts[sid]) or snippet in target["excerpt"]:
                continue
            target["excerpt"] += marker + snippet
            remaining -= len(marker) + len(snippet)
            contexts[sid] -= _terms(snippet)


def _extract(contexts, sources, total_chars, records):
    if not contexts:
        return []
    cited = [s for s in sources if s["source_id"] in contexts]
    originals = defaultdict(list)
    partial = set()
    if records is not None:
        keys = {_key(s["url"]) for s in cited}
        for item in recorded_excerpts(records):
            key = _key(item["url"])
            if key not in keys or item["text"] in originals[key]:
                continue
            originals[key].append(item["text"])
            if item["truncated"] or item["tool"] == "web_search":
                partial.add(key)
        cited = [
            dict(s, excerpt="\n\n".join(originals[key]), truncated=key in partial)
            if originals[key]
            else s
            for s in cited
            for key in [_key(s["url"])]
        ]
    remaining = total_chars
    result = []
    for pos, row in enumerate(sorted(cited, key=lambda s: len(s["excerpt"]))):
        budget = min(4500, remaining // (len(cited) - pos))
        if budget < 1:
            break
        sid = row["source_id"]
        quote = relevant_excerpt(row["excerpt"], "\n".join(contexts[sid]), budget)
        result.append(
            dict(
                source_id=sid,
                excerpt=quote,
                truncated=row["truncated"] or len(quote) < len(row["excerpt"]),
            )
        )
        remaining -= len(quote)
    return result


def _prioritize(used, sources, relevance_text):
    """Separate reads, other references and discovery results before budgeting."""
    terms = _terms(relevance_text)
    cited = cited_urls(relevance_text, (sources[k]["url"] for k in used))

    def rank(key):
        row = sources[key]
        title_overlap = len(terms & _terms(row["title"]))
        body_overlap = len(terms & _terms(row["texts"][0][:2200]))
        return -title_overlap, -body_overlap, row["url"]

    reads, references, head, tail = [], [], [], []
    represented = set()
    for key in sorted(used, key=rank):
        row = sources[key]
        if "web_read" in row["tools"]:
            reads.append(key)
        elif row["url"] in cited:
            references.append(key)
        elif row["entries"] - represented:
            head.append(key)
            represented.update(row["entries"])
        else:
            tail.append(key)
    reads.sort(key=lambda k: sources[k]["url"] not in cited)
    return reads, references, head + tail, cited


def _water_fill(keys, texts, budget, cap, weights):
    """Release unused shares from short documents within a single tier."""
    capacity = {k: min(len(texts[k]), cap) for k in keys}
    weight = sum(weights.values())
    limits = {}
    for k in sorted(keys, key=lambda k: capacity[k] / weights[k]):
        limits[k] = min(capacity[k], budget * weights[k] // weight)
        weight -= weights[k]
        budget -= limits[k]
    return limits


def _allocate(used, sources, context, total, per_source, max_sources):
    """Yield (key, excerpt) in packet order. Empty excerpts denote omissions."""
    if max_sources is not None and max_sources < 1:
        raise ValueError("Invalid maximum source count")
    reads, references, snippets, cited = _prioritize(used, sources, context)
    texts = {k: "\n\n".join(sources[k]["texts"]) for k in used}
    remaining = total
    for tier, cap in ((reads, 12000), (references, 8000)):
        if tier is reads:
            budget = int(total * 0.60)
            weights = {k: 2 if sources[k]["url"] in cited else 1 for k in tier}
        else:
            reserve = int(total * 0.15) if snippets else 0
            budget = max(0, remaining - reserve)
            weights = {k: 1 for k in tier}
        limits = _water_fill(tier, texts, budget, min(per_source, cap), weights)
        for k in tier:
            excerpt = relevant_excerpt(texts[k], context, limits[k])
            remaining -= len(excerpt)
            yield k, excerpt

    kept = len(reads) + len(references)
    for k in snippets:
        text = texts[k]
        limit = min(len(text), 3500, per_source, remaining)
        if (max_sources is not None and kept >= max_sources) or limit < min(len(text), 1500):
            yield k, ""
            continue
        excerpt = relevant_excerpt(text, context, limit)
        # Non-overlapping windows near boundaries can underfill the last slot.
        # Keep one contiguous window in that case, anchored on the best match.
        if len(excerpt) < min(len(text), 1500):
            anchor = relevant_excerpt(text, context, 900)
            start = min(text.index(anchor), len(text) - limit)
            excerpt = text[start : start + limit]
        remaining -= len(excerpt)
        kept += 1
        yield k, excerpt


def prepare_source_review(
    session_file,
    draft,
    *,
    per_source_chars=8000,
    total_chars=96000,
    extra_source_urls=(),
    records=None,
    prioritize=False,
    relevance_text="",
    max_sources=None,
):
    """Return exact recorded excerpts for cited sources, with explicit truncation.

    A one-character hostname typo is corrected only if the recorded source has
    the identical path/query and is the unique such match. No factual text is edited.
    """
    if per_source_chars < 100 or total_chars < per_source_chars:
        raise ValueError("invalid source packet limits")
    packet = dict(
        sources=[],
        unmatched_citations=[],
        url_corrections=[],
        excerpt_char_limit=total_chars,
        omitted_sources=[],
    )
    if not Path(session_file).exists():
        return draft, packet
    if records is None:
        records = save_search_results(session_file)["records"]
    sources = {}
    for item in recorded_excerpts(records):
        key = _key(item["url"])
        if key is None:
            continue
        row = sources.setdefault(
            key,
            dict(
                url=item["url"],
                title=item["title"],
                texts=[],
                source_truncated=False,
                tools=set(),
                entries=set(),
            ),
        )
        row["entries"].add(item["entry_id"])
        row["source_truncated"] |= item["truncated"]
        row["tools"].add(item["tool"])
        if item["text"] not in row["texts"]:
            row["texts"].append(item["text"])

    used = []
    for url in dict.fromkeys(
        [*extra_source_urls, *LINK.findall(draft), *re.findall(r"<(https?://[^<>\s]+)>", draft)]
    ):
        key = _key(url)
        if key is None:
            packet["unmatched_citations"].append(url)
            continue
        if key not in sources:
            host, path, query = key
            matches = [
                k
                for k in sources
                if k[1:] == (path, query)
                and len(k[0]) == len(host)
                and sum(a != b for a, b in zip(k[0], host)) == 1
            ]
            if len(matches) == 1:
                target = sources[matches[0]]["url"]
                draft = draft.replace("](" + url + ")", "](" + target + ")")
                packet["url_corrections"].append(
                    dict(
                        original=url,
                        recorded=target,
                        basis="unique recorded path/query with one-character hostname difference",
                    )
                )
                key = matches[0]
            else:
                packet["unmatched_citations"].append(url)
                continue
        if key not in used:
            used.append(key)
    if prioritize:
        allocation = _allocate(
            used, sources, relevance_text, total_chars, per_source_chars, max_sources
        )
    else:
        allocation = _legacy_excerpts(used, sources, total_chars, per_source_chars)
    for key, text in allocation:
        row = sources[key]
        if not text:
            packet["omitted_sources"].append(row["url"])
            continue
        truncated = len(text) < len("\n\n".join(row["texts"]))
        packet["sources"].append(
            dict(
                url=row["url"],
                title=row["title"],
                excerpt=text,
                truncated=truncated or row["source_truncated"],
                tools=sorted(row["tools"]),
                independently_verified=False,
            )
        )
    return draft, packet


def _legacy_excerpts(used, sources, remaining, per_source_chars):
    """Preserve the unranked citation audit's head/tail truncation."""
    for key in used:
        text = "\n\n".join(sources[key]["texts"])
        limit = min(per_source_chars, remaining)
        if limit <= 0 or (limit < 100 and len(text) > limit):
            yield key, ""
            continue
        if len(text) > limit:
            marker = "\n[EXCERPT TRUNCATED]\n"
            half = (limit - len(marker)) // 2
            text = text[:half] + marker + text[-(limit - len(marker) - half) :]
        remaining -= len(text)
        yield key, text

"""Conservative additions without changing the submitted Phase 1 engines."""


def adjunct_candidates(doc):
    # Only adjuncts attached to the root; noun-attached prepositions can change
    # referents when moved. Reject discontinuous spans and short fragments.
    if not doc or len(list(doc.sents)) != 1:
        return []
    root = next((t for t in doc if t.dep_ == 'ROOT'), None)
    if root is None:
        return []
    terminal = doc[-1].text if doc[-1].text in '.?!' else ''
    end = len(doc) - int(bool(terminal))
    allowed = {'during', 'before', 'after', 'despite', 'within', 'without'}
    output = []
    for token in doc:
        if token.dep_ != 'prep' or token.head != root or token.text.lower() not in allowed:
            continue
        indices = sorted(t.i for t in token.subtree)
        start, stop = indices[0], indices[-1] + 1
        if indices != list(range(start, stop)) or stop > end:
            continue
        part = doc[start:stop].text.strip(' ,')
        if start > 0 and stop == end:
            rest = doc[:start].text.strip(' ,')
            if len(rest.split()) >= 4:
                output.append((f'{part[0].upper() + part[1:]}, {rest}{terminal}', 'adjunct_fronting'))
        elif start == 0 and stop < end:
            rest = doc[stop:end].text.strip(' ,')
            if len(rest.split()) >= 4:
                output.append((f'{rest[0].upper() + rest[1:]}, {part[0].lower() + part[1:]}{terminal}', 'adjunct_postposing'))
    return output

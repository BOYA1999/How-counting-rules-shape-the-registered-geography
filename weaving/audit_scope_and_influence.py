"""Compare classification boundaries and omit each retained code once."""
from itertools import combinations
from collections import Counter
import json

from analyze_registry import OUT, alternate_rows, footprint, read, write
from compare_registry import published_totals, read_coded


def counts(rows):
    totals = footprint(rows)
    extensions = [r for r in rows if r['entry_type'] == 'extension']
    added = {(r['code'],r['province']) for r in extensions} - {
        (r['code'],r['province']) for r in rows if r['entry_type'] == 'new'}
    row_counts = Counter(r['province'] for r in extensions)
    link_counts = Counter(province for _,province in added)
    pairs = list(combinations(sorted({r['province'] for r in rows}),2))
    reversals = sum((row_counts[a]-row_counts[b])*(link_counts[a]-link_counts[b]) < 0 for a,b in pairs)
    return dict(**totals, growth_percent=round(100*len(added)/totals['new_links'],4),
                province_pairs=len(pairs), opposite_strict_orders=reversals)


def main():
    corrected = read_coded()
    alternate = alternate_rows()
    originals = {r['record_id'] for r in read('national_title_candidates.csv')}
    previous = [r for r in corrected if r['record_id'] in originals]
    paper = [r for r in alternate if r['decision']=='paper_weaving']
    batik = [r for r in alternate if r['decision']=='associated_weaving']
    reference = read('national_arts_skills_code_totals.csv')
    codes = {r['code'] for r in corrected}
    peers = [r for r in reference if r['code'] not in codes]
    benchmark = published_totals(peers,'Corrected focal-code complement')
    scope = []
    for name, rows in [('Original title screen',previous), ('Corrected corpus',corrected),
                       ('Corrected corpus plus paper weaving',corrected+paper),
                       ('Corrected corpus plus associated household weaving',corrected+batik),
                       ('Corrected corpus plus both boundary cases',corrected+paper+batik)]:
        used = {r['code'] for r in rows}
        other = published_totals([r for r in reference if r['code'] not in used],'Complement')
        scope.append(dict(scope=name, **counts(rows),
                          comparator_codes=other['codes'], comparator_growth_percent=other['growth_percent']))
    write('alternate_title_review.csv',alternate)
    write('classification_scope_comparison.csv',scope)
    dropped = []
    for code in sorted(codes):
        kept = [r for r in corrected if r['code']!=code]
        totals = counts(kept)
        above = totals['additional_links']*benchmark['original_links'] > benchmark['added_links']*totals['new_links']
        dropped.append(dict(omitted_code=code, **totals, exceeds_fixed_comparator=int(above)))
    write('leave_one_code_out.csv',dropped)
    summary = dict(scopes=scope, comparator=benchmark, deletions=len(dropped),
                   at_or_below_benchmark=[r['omitted_code'] for r in dropped if not r['exceeds_fixed_comparator']],
                   deletion_growth_range=[min(r['growth_percent'] for r in dropped),
                                          max(r['growth_percent'] for r in dropped)])
    (OUT/'scope_and_influence.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__ == '__main__':
    main()

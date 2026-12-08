"""Test how alternative register units change provincial counts."""
from collections import Counter
from itertools import combinations
import json

from analyze_registry import OUT, read, write
from compare_registry import published_totals, read_coded


def main():
    retained = read_coded()
    initial = [r for r in retained if r['entry_type'] == 'new']
    extended = [r for r in retained if r['entry_type'] == 'extension']
    initial_links = {(r['code'], r['province']) for r in initial}
    extension_links = {(r['code'], r['province']) for r in extended}
    added_links = extension_links - initial_links
    existing_rows = sum((r['code'], r['province']) in initial_links for r in extended)
    repeated_new_rows = len(extended) - existing_rows - len(added_links)
    initial_provinces = {r['province'] for r in initial}
    all_provinces = {r['province'] for r in retained}
    scopes = []
    for label, first, added in [
        ('Subitems', len(initial), len(extended)),
        ('Code–province links', len(initial_links), len(added_links)),
        ('Applicant provinces', len(initial_provinces), len(all_provinces-initial_provinces)),
    ]:
        scopes.append(dict(unit=label, initial=first, with_extensions=first+added, added=added,
                           growth_percent=round(100*added/first,2)))
    write('counting_unit_comparison.csv', scopes)
    initial_by_province = Counter(r['province'] for r in initial)
    extension_by_province = Counter(r['province'] for r in extended)
    initial_codes = Counter(province for _, province in initial_links)
    new_codes = Counter(province for _, province in added_links)
    provinces = sorted(all_provinces)
    rows = [dict(province=p, initial_subitems=initial_by_province[p], extension_subitems=extension_by_province[p],
                 initial_code_links=initial_codes[p], new_code_links=new_codes[p],
                 new_province=int(not initial_codes[p])) for p in provinces]
    write('counting_units_by_province.csv', rows)
    rank_swaps = sum((extension_by_province[a]-extension_by_province[b])*(new_codes[a]-new_codes[b]) < 0
                     for a,b in combinations(provinces,2))
    category = {r['code']:r for r in read('national_arts_skills_code_totals.csv')}
    counts = Counter(r['code'] for r in retained)
    incomplete = [dict(code=code, retained=counts[code], all_subitems=int(category[code]['records']))
                  for code in sorted(counts) if int(category[code]['records']) != counts[code]]
    full = published_totals([category[c] for c in sorted(counts)], 'Administrative whole families')
    without_bamboo = published_totals([category[c] for c in sorted(counts) if c!='VII-51'],
                                      'Administrative whole families without VII-51')
    write('whole_family_sensitivity.csv',[full,without_bamboo])
    result = dict(scopes=scopes, extension_rows_already_linked=existing_rows,
                  repeat_rows_in_new_links=repeated_new_rows, strict_gain_order_reversals=rank_swaps,
                  pairwise_comparisons=len(provinces)*(len(provinces)-1)//2,
                  retained_families=len(counts), families_with_unretained_subitems=incomplete,
                  whole_families=[full,without_bamboo])
    (OUT/'counting_unit_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()

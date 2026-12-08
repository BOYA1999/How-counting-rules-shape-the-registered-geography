"""Compute the footprints of national weaving designations and a named regional comparison."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata

RAW = Path(os.environ.get('WEAVING_INPUT_DIR', '01_raw_data'))
OUT = Path(os.environ.get('WEAVING_OUTPUT_DIR', '03_data_interaction'))
PLAITS = {'VII-51', 'VII-54', 'VII-55', 'VII-92', 'VII-97', 'VII-123'}
MIXED = {'VII-106', 'VIII-19', 'VIII-101', 'VIII-247'}
CHILD_EXCLUSIONS = {'清水丝绵': 'silk floss', '辑里湖丝': 'raw silk',
                    '东乡族擀毡': 'felting', '维吾尔族花毡': 'felting'}


def read(name):
    with (RAW / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify(row):
    if row['code'] in {'VIII-168', 'VIII-173'}:
        return 'excluded', 'culinary sense of xi'
    for term, reason in CHILD_EXCLUSIONS.items():
        if term in row['project_name']:
            return 'excluded', 'child title names ' + reason
    if row['code'] in PLAITS:
        return 'plant plaiting', 'named plaiting or plaited product family'
    if row['code'] in MIXED:
        return 'mixed textile', 'weaving or textile construction with other operations'
    return 'textile weaving', 'weaving or textile title without contrary child focus'


def alternate_rows():
    candidates = {r['subitem_id']: r for r in read('alternate_title_candidates.csv')}
    review = read('alternate_title_review.csv')
    assert len(review) == len(candidates) and {r['subitem_id'] for r in review} == set(candidates)
    rows = []
    for decision in review:
        source = candidates[decision['subitem_id']]
        rows.append(dict(record_id=source['subitem_id'], code=source['project_code'],
                         project_name=source['project_name'], category=source['category'],
                         batch=source['batch_no'], year=source['publish_year'],
                         entry_type=source['entry_type'], applicant=source['region_raw'], province=source['province'],
                         official_detail_url=decision['official_detail_url'], study_class=decision['study_class'],
                         eligibility_note=decision['basis'], decision=decision['decision'],
                         corroborating_url=decision['corroborating_url'], locator=decision['locator']))
    return rows


def footprint(rows):
    new = [r for r in rows if r['entry_type'] == 'new']
    old = {(r['code'], r['province']) for r in new}
    all_links = {(r['code'], r['province']) for r in rows}
    return dict(records=len(rows), new_records=len(new), codes=len({r['code'] for r in rows}),
                new_codes=len({r['code'] for r in new}), provinces=len({r['province'] for r in rows}),
                new_provinces=len({r['province'] for r in new}), links=len(all_links),
                new_links=len(old), additional_links=len(all_links - old))


def norm(text):
    return re.sub(r'[^\w]', '', unicodedata.normalize('NFKC', text)).casefold()


def main():
    OUT.mkdir(exist_ok=True)
    meta = json.loads((RAW / 'national_snapshot.json').read_text(encoding='utf-8'))
    data = read('national_title_candidates.csv')
    regional = read('two_province_art_and_skill_review.csv')
    background = read('national_register_counts.csv')
    older = read('published_denominators.csv')
    provinces = {r['province'] for r in older}
    valid = read('direct_official_checks.csv')
    assert sum(int(r['records']) for r in background) == meta['records'] == 3610
    assert len(data) == meta['screen_candidates'] and len(regional) == meta['regional_traditional_checks']
    by_id = {r['record_id']: r for r in data}
    assert len(by_id) == len(data)
    for row in data:
        assert row['entry_type'] in {'new', 'extension'} and re.search(meta['screen'], row['project_name'])
        row['study_class'], row['eligibility_note'] = classify(row)
    for check in valid:
        assert all(by_id[check['record_id']][k] == check[k] for k in ('code', 'year', 'entry_type', 'province'))

    alternate = alternate_rows()
    assert set(by_id).isdisjoint(r['record_id'] for r in alternate)
    corrected = [{key: r[key] for key in data[0]} for r in alternate if r['decision'] == 'include']
    title_count = len(data)
    lexical = footprint(data)
    data.extend(corrected)
    include = [r for r in data if r['study_class'] != 'excluded']
    narrow = [r for r in include if r['study_class'] != 'mixed textile']
    groups = defaultdict(list)
    for row in include:
        groups[row['code']].append(row)
    codes = [dict(code=k, study_class=rs[0]['study_class'], **footprint(rs)) for k, rs in sorted(groups.items())]
    bamboo = next(row for row in codes if row['code'] == 'VII-51')
    assert bamboo['records'] == 12
    scenarios = [dict(scenario=label, **footprint(rs))
                 for label, rs in [('title cues', data[:title_count]), ('reviewed', include), ('exclude mixed textile', narrow)]]
    scenarios.extend(dict(scenario='omit ' + code, **footprint([r for r in include if r['code'] != code]))
                     for code in sorted(groups))
    counts = Counter()
    for row in background:
        counts[row['province'], row['year']] += int(row['records'])
    comparisons = []
    for row in older:
        for y in ('2006', '2008', '2011', '2014', '2021'):
            n = counts[row['province'], y]
            comparisons.append(dict(province=row['province'], year=y, retrieved=n, published=int(row[y]),
                                    difference=n-int(row[y])))
    regions = []
    for province in sorted({r['province'] for r in background}):
        n = sum(v for (p, _), v in counts.items() if p == province)
        f = footprint([r for r in include if r['province'] == province])
        regions.append(dict(province=province, national_catalogue_rows=n, per_hundred=round(100*f['records']/n,6), **f))
    lower = []
    for row in read('provincial_anchors.csv'):
        assert int(row['year']) <= 2021
        matches = [r['record_id'] for r in regional if r['province'] == row['province']
                   and norm(row['token']) in norm(r['project_name'])]
        lower.append({**row, 'named_hits': len(matches), 'matched_ids': ';'.join(matches)})
    local = [r for r in include if r['province'] in provinces]
    assert {r['record_id'] for r in local}.issubset({r['record_id'] for r in regional})
    result = dict(snapshot_records=meta['records'], snapshot_codes=meta['unique_codes'], title_candidates=title_count,
                  alternate_title_candidates=len(alternate), recovered_rows=len(corrected),
                  reviewed=footprint(include), strict=footprint(narrow), lexical=lexical,
                  class_totals=dict(Counter(r['study_class'] for r in include)),
                  reviewed_by_year=dict(sorted(Counter(r['year'] for r in include).items())),
                  bamboo=bamboo, regional_records=local, regional_reviewed_titles=len(regional),
                  provincial_anchors=len(lower), provincial_named_matches=sum(x['named_hits'] > 0 for x in lower),
                  direct_provincial_anchors=sum(x['access'] == 'direct' for x in lower), direct_row_checks=len(valid),
                  deletion_added_links_range=[min(x['additional_links'] for x in scenarios[3:]),
                                              max(x['additional_links'] for x in scenarios[3:])],
                  input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RAW.glob('*')) if p.is_file()})
    for name, rows in [('national_coded_candidates.csv',data), ('code_footprints.csv',codes),
                       ('province_footprints.csv',regions), ('sensitivity.csv',scenarios),
                       ('denominator_comparison.csv',comparisons), ('provincial_named_comparison.csv',lower)]:
        write(name, rows)
    (OUT/'registry_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in {'regional_records','input_sha256'}}, ensure_ascii=False))


if __name__ == '__main__':
    main()

"""Compare code footprints and audit named cross-register links."""
from collections import Counter, defaultdict
from statistics import mean
import json

from analyze_registry import OUT, RAW, footprint, norm, read, write


def published_totals(totals, label):
    base = sum(int(r['new_provinces']) for r in totals)
    combined = sum(int(r['all_provinces']) for r in totals)
    return dict(group=label, codes=len(totals), rows=sum(int(r['records']) for r in totals),
                original_links=base, all_links=combined, added_links=combined-base,
                growth_percent=round(100*(combined-base)/base, 2))


def observed_totals(items, label):
    f = footprint(items)
    return dict(group=label, codes=f['codes'], rows=f['records'],
                original_links=f['new_links'], all_links=f['links'],
                added_links=f['additional_links'],
                growth_percent=round(100*f['additional_links']/f['new_links'], 2))


def stratum(row):
    return (row['code'].split('-')[0], int(row['first_new_year']), int(row['new_provinces']))


def match_registry(regional):
    by_id = {r['record_id']: r for r in regional}
    anchors = read('provincial_anchors.csv')
    additional = {r['id']: r for r in read('named_entity_audit.csv')}
    entries = anchors + list(additional.values())
    result = []
    for row in entries:
        pool = [r for r in regional if r['province'] == row['province']]
        exact_ids = sorted(r['record_id'] for r in pool
                           if norm(r['project_name']) == norm(row['designation']))
        audit = additional.get(row['id'])
        near = by_id[audit['candidate_id']] if audit else None
        confirmed = bool(audit and audit['match'] == 'same_entity')
        if near:
            assert near['province'] == row['province']
        if confirmed and exact_ids:
            assert exact_ids == [near['record_id']]
        if not confirmed:
            assert not exact_ids
        outcome = ('literal' if exact_ids else 'verified_alias') if confirmed else 'no_verified_link'
        source = row.get('regional_source') or row['source']
        result.append(dict(id=row['id'], province=row['province'], prefecture=row['city'],
                           regional_title=row['designation'], year=row['year'],
                           regional_source=source, locator=row['locator'],
                           candidate_id=near['record_id'] if near else '',
                           candidate_title=near['project_name'] if near else '',
                           candidate_applicant=near['applicant'] if near else '',
                           candidate_source=near['official_detail_url'] if near else '',
                           literal_hits=len(exact_ids), verified_link=outcome,
                           supplementary_source=audit['supplementary_source'] if audit else '',
                           notes=audit['reason'] if audit else 'No verified same-entity candidate in the inspected national rows.'))
    return result


def main():
    selected = read_coded()
    codes = {r['code'] for r in selected}
    totals = read('national_arts_skills_code_totals.csv')
    census = json.loads((RAW/'national_arts_skills_snapshot.json').read_text(encoding='utf-8'))
    assert len({r['code'] for r in totals}) == len(totals)
    assert codes <= {r['code'] for r in totals}
    other = [r for r in totals if r['code'] not in codes]
    lookup = {r['code']: r for r in totals}
    records_by_code = defaultdict(list)
    for r in selected:
        records_by_code[r['code']].append(r)
    for code, rows in records_by_code.items():
        row = lookup[code]
        f = footprint(rows)
        assert int(row['first_new_year']) == min(int(a['year']) for a in rows if a['entry_type'] == 'new')
        assert int(row['new_provinces']) >= f['new_links']
        assert int(row['all_provinces']) >= f['links']
    comp = [observed_totals(selected, 'Weaving'),
            observed_totals([r for r in selected if r['code'] != 'VII-51'], 'Weaving without bamboo'),
            published_totals(other, 'Other traditional arts and skills')]
    for prefix, label in [('VII-', 'traditional arts'), ('VIII-', 'traditional skills')]:
        comp.append(observed_totals([r for r in selected if r['code'].startswith(prefix)], 'Weaving / '+label))
        comp.append(published_totals([r for r in other if r['code'].startswith(prefix)], 'Other / '+label))
    b, a = census['national_new_code_province_links'], census['national_all_code_province_links']
    comp.append(dict(group='All register categories', codes=census['national_codes'],
                     rows=census['national_subitems'], original_links=b, all_links=a,
                     added_links=a-b, growth_percent=round(100*(a-b)/b, 2)))
    write('comparator_footprints.csv', comp)

    control_groups = defaultdict(list)
    for r in other:
        control_groups[stratum(r)].append(int(r['all_provinces']) - int(r['new_provinces']))
    strata = []
    for code, rows in sorted(records_by_code.items()):
        cat, first, _ = stratum(lookup[code])
        f = footprint(rows)
        peers = control_groups[cat, first, f['new_links']]
        strata.append(dict(code=code, category=cat, first_new_year=first,
                           new_provinces=f['new_links'], reference_codes=len(peers),
                           observed_gain=f['additional_links'],
                           reference_mean_gain=round(mean(peers), 8) if peers else ''))
    write('stratified_code_comparison.csv', strata)
    comparisons = []
    for name, exclude in [('All matched', set()), ('Without bamboo', {'VII-51'}),
                          ('Exclude singleton strata', set()), ('Without bamboo or singleton strata', {'VII-51'})]:
        cohort = [r for r in strata if r['code'] not in exclude and
                  r['reference_codes'] >= (2 if 'singleton' in name else 1)]
        comparisons.append(dict(scope=name, strata_supported_codes=len(cohort),
                                observed_gain=sum(r['observed_gain'] for r in cohort),
                                reference_expected_gain=round(sum(r['reference_mean_gain'] for r in cohort), 6)))
    write('stratified_sensitivity.csv', comparisons)
    regional = read('two_province_art_and_skill_review.csv')
    assert len(regional) == census['national_regional_arts_skills_subitems']
    links = match_registry(regional)
    write('named_entity_resolution.csv', links)
    regional_by_id = {r['record_id']:r for r in regional}
    edges = read('borderline_description_review.csv')
    for r in edges:
        before = regional_by_id[r['record_id']]
        assert r['record_id'] not in {b['record_id'] for b in selected}
        assert r['national_source'] == before['official_detail_url']
        r['title'] = before['project_name']
        r['retained_under_primary_practice_rule'] = 'no'
    write('borderline_description_decisions.csv', edges)
    result = dict(comparators=comp, strata=comparisons, unmatched_codes=[r['code'] for r in strata if not r['reference_codes']],
                  regional_cases=len(links), entity_outcomes=dict(Counter(r['verified_link'] for r in links)),
                  description_reviews=len(edges), date='2026-11-20')
    (OUT/'revision_summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


def read_coded():
    import csv
    with (OUT/'national_coded_candidates.csv').open(encoding='utf-8-sig', newline='') as source:
        return [r for r in csv.DictReader(source) if r['study_class'] != 'excluded']


if __name__ == '__main__':
    main()
